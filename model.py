from dataclasses import dataclass

import numpy as np
import torch

from allocator import Queries, oof_data, train_allocator
from bridge import build_bridge, matrix
from dense import (
    train_bprmf,
    train_retrieval,
    learned_attention_features,
    bprmf_scores,
    eval_item_gate,
    select_gate,
    zscore,
)


@dataclass(frozen=True)
class Config:
    seed: int = 2040
    neighbors: int = 256
    correction: float = 0.1
    gamma: float = 0.0
    dim: int = 128
    epochs: int = 100
    batch: int = 8192
    lr: float = 0.001
    retrieval_lr: float = 0.001
    retrieval_epochs: int = 20
    retrieval_k: int = 50
    tau: float = 0.1
    shrink: float = 5.0
    folds: int = 3
    allocator_epochs: int = 100
    allocator_lr: float = 0.01
    eval_every: int = 10
    user_batch: int = 128

    def __post_init__(self):
        if (
            self.neighbors < 1
            or not 0 <= self.correction <= 1
            or not np.isfinite(self.gamma)
            or self.gamma < 0
        ):
            raise ValueError("Expected K >= 1, lambda in [0, 1] and finite gamma >= 0")


class IEA_CDR:
    def __init__(self, config, device):
        self.config = config
        self.device = device

    def fit(self, data):
        cfg = self.config
        su, si = data.source.T
        tu, ti = data.target.T
        shared = np.intersect1d(np.unique(su), np.unique(tu))
        if len(shared) <= cfg.retrieval_k:
            raise ValueError("Shared user count must exceed the retrieval neighborhood size")
        valid_users, valid_items = data.candidates("valid", cfg.seed)
        self.shared = torch.as_tensor(shared, device=self.device)
        self.offset = data.n_source
        self.pop = np.bincount(ti, minlength=data.n_target)
        log_pop = np.log1p(self.pop)
        self.pop_z = (log_pop - log_pop.mean()) / (log_pop.std() + 1e-8)

        def factorize(users, items, size, seed):
            return train_bprmf(
                users,
                items,
                data.n_users,
                size,
                cfg.epochs,
                cfg.dim,
                cfg.lr,
                cfg.batch,
                seed,
                self.device,
            )

        self.source = factorize(su, si, data.n_source, cfg.seed)
        self.target = factorize(tu, ti, data.n_target, cfg.seed + 1)
        self.projection, self.retrieval_epoch, _ = train_retrieval(
            self.source,
            self.target,
            torch.as_tensor(shared),
            shared,
            tu,
            ti,
            valid_users,
            valid_items,
            cfg,
        )
        self.merged = factorize(
            np.r_[su, tu], np.r_[si, ti + self.offset], self.offset + data.n_target, cfg.seed + 2
        )
        self.gate, _ = select_gate(*self.dense_features(valid_users, valid_items))

        self.histories = matrix(su, si, (data.n_users, data.n_source))
        targets = matrix(tu, ti, (data.n_users, data.n_target))
        self.graph = build_bridge(
            self.histories[shared], targets[shared], topk=cfg.neighbors, shrink=cfg.shrink
        )
        valid = Queries(self.histories, valid_users, valid_items, self.pop, cfg.seed)
        batches, _ = oof_data(self.histories, targets, shared, cfg.seed, cfg, self.device)
        self.allocator, self.allocator_epoch = train_allocator(
            batches, valid, valid.features(self.graph, self.device), cfg.seed, cfg, self.device
        )
        return self

    def dense_features(self, users, items):
        scores, features = learned_attention_features(
            self.projection,
            self.source,
            self.target,
            self.shared,
            users,
            items,
            self.device,
            self.config.retrieval_k,
            self.config.tau,
        )
        merged = bprmf_scores(self.merged, users, items, self.offset)
        return zscore(scores), zscore(merged), features, self.pop_z[items]

    @torch.no_grad()
    def score(self, users, items):
        cfg = self.config
        retrieval, merged, features, pop = self.dense_features(users, items)
        choice = self.gate
        raw = eval_item_gate(features, pop, choice["gate"], choice["gate_params"])
        eta = choice["eta"]
        gate = ((1 - eta) * choice["lambda"] + eta * raw).astype(np.float32)
        dense = zscore(gate * retrieval + (1 - gate) * merged)
        queries = Queries(self.histories, users, items, self.pop, cfg.seed)
        evidence, reachable, retain = queries.score(self.graph, self.allocator, self.device)
        strength = cfg.correction * np.power(np.clip(retain, 0, 1), cfg.gamma)[:, None]
        weight = strength * reachable.astype(np.float64)
        return weight * zscore(evidence) + (1 - weight) * dense
