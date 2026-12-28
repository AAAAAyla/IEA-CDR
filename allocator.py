import math
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from bridge import build_bridge, row


class EvidenceAllocator(nn.Module):

    def __init__(self):
        super().__init__()
        self.edge_coef = nn.Parameter(torch.zeros(2))
        self.retain_coef = nn.Parameter(torch.zeros(4))
        self.retain_bias = nn.Parameter(torch.tensor(math.log(9.0)))

    def forward(
        self, strength: Tensor, support: Tensor, history_length: Tensor
    ) -> tuple[Tensor, Tensor]:
        if strength.ndim != 2 or support.shape != strength.shape:
            raise ValueError("strength and support must have matching shape [R,K]")
        if history_length.shape != strength.shape[:1]:
            raise ValueError("history_length must have shape [R]")
        if not strength.is_floating_point():
            raise TypeError("strength must be a floating-point tensor")

        valid = strength > 0
        mass = torch.where(valid, strength, 0.0)
        if mass.shape[1] > 1:
            largest = mass.amax(dim=1, keepdim=True)
            safe_max = torch.finfo(mass.dtype).max / (mass.shape[1] + 1)
            mass = mass / torch.where(largest > safe_max, largest, 1.0)
        total = mass.sum(dim=1, keepdim=True)
        covered = total[:, 0] > 0
        base = mass / torch.where(covered[:, None], total, 1.0)

        log_support = torch.where(valid, support, 0).to(strength.dtype).clamp_min(0).log1p()
        delta = (self.edge_coef[0] * base + self.edge_coef[1] * log_support).tanh()
        change = delta.expm1()
        real = base * (1.0 + change) / (1.0 + (base * change).sum(dim=1, keepdim=True))

        row_features = torch.stack(
            (
                (base * log_support).sum(dim=1),
                base.square().sum(dim=1),
                valid.sum(dim=1).to(strength.dtype).log1p(),
                history_length.to(strength.dtype).clamp_min(0).log1p(),
            ),
            dim=1,
        )
        logit = row_features @ self.retain_coef.to(row_features.dtype) + self.retain_bias
        retain = torch.where(covered, logit.sigmoid(), 0.0)
        return real * retain[:, None], 1.0 - retain


def folds(warm, k, seed):
    if not 2 <= k <= len(warm):
        raise ValueError("invalid fold count")
    parts = np.array_split(np.random.default_rng(seed + 37001).permutation(warm), k)
    for j, held in enumerate(parts):
        support = np.sort(np.concatenate([p for i, p in enumerate(parts) if i != j]))
        assert not np.intersect1d(support, held).size
        yield support, held


@dataclass
class Batch:
    strength: torch.Tensor
    support: torch.Tensor
    histlen: torch.Tensor
    row_user: torch.Tensor
    hit_edges: torch.Tensor
    hit_group: torch.Tensor
    group_user: torch.Tensor
    n_users: int


def prepare_batch(bridge, source, target, users, device):
    hists, owners, lens, hit_edges, hit_group, group_user = [], [], [], [], [], []
    r0 = p0 = 0
    total_pos = 0
    for u in users:
        h, p = row(source, u), row(target, u)
        total_pos += len(p)
        if not len(h) or not len(p):
            continue
        ids = bridge.ids[h].ravel()
        pos_idx = np.searchsorted(p, ids)
        hits = np.flatnonzero((pos_idx < len(p)) & (p[np.minimum(pos_idx, len(p) - 1)] == ids))
        if not len(hits):
            continue
        covered, groups = np.unique(pos_idx[hits], return_inverse=True)
        b = len(hists)
        hists.append(h)
        owners.append(np.full(len(h), b))
        lens.append(np.full(len(h), len(h), dtype=np.float32))
        hit_edges.append(r0 * bridge.ids.shape[1] + hits)
        hit_group.append(p0 + groups)
        group_user.append(np.full(len(covered), b))
        r0 += len(h)
        p0 += len(covered)
    if not hists:
        return None, total_pos, 0
    h = np.concatenate(hists)
    tensor = lambda a: torch.as_tensor(a, device=device)
    index = lambda parts: tensor(np.concatenate(parts).astype(np.int64, copy=False))
    return (
        Batch(
            tensor(bridge.strength[h]),
            tensor(bridge.support[h]),
            tensor(np.concatenate(lens)),
            index(owners),
            index(hit_edges),
            index(hit_group),
            index(group_user),
            len(hists),
        ),
        total_pos,
        p0,
    )


def conditional_nll(model, b):
    w, _ = model(b.strength, b.support, b.histlen)
    total = w.new_zeros(b.n_users).index_add_(0, b.row_user, w.sum(1))
    mass = w.new_zeros(len(b.group_user)).index_add_(0, b.hit_group, w.reshape(-1)[b.hit_edges])
    return (total[b.group_user].clamp_min(1e-20).log() - mass.clamp_min(1e-20).log()).mean()


def oof_data(source, target, warm, seed, args, device):
    batches, stats = [], []
    for support, held in folds(warm, args.folds, seed):
        graph = build_bridge(
            source[support], target[support], topk=args.neighbors, shrink=args.shrink
        )
        seen = covered = contributing = 0
        for start in range(0, len(held), args.user_batch):
            b, total, hits = prepare_batch(
                graph, source, target, held[start : start + args.user_batch], device
            )
            seen += total
            covered += hits
            if b is not None:
                batches.append(b)
                contributing += b.n_users
        stats.append(
            dict(
                support_users=len(support),
                held_users=len(held),
                contributing_users=contributing,
                held_positives=seen,
                covered_positives=covered,
            )
        )
        del graph
    if not batches or sum(s["held_positives"] for s in stats) != target[warm].nnz:
        raise RuntimeError("empty supervision or incomplete cross-fit")
    return batches, stats


def ranks_for(c, evidence, tie_order):
    e = evidence[c]
    t = tie_order[c]
    better = (e[:, 1:] > e[:, :1]) | ((e[:, 1:] == e[:, :1]) & (t[:, 1:] > t[:, :1]))
    return 1 + better.sum(axis=1)


def rank_metrics(r):
    return {
        "valid_HR@10": float((r <= 10).mean()),
        "valid_NDCG@10": float(np.where(r <= 10, 1 / np.log2(1 + r), 0).mean()),
        "valid_MRR": float((1 / r).mean()),
    }


class Queries:
    def __init__(self, source, users, candidates, target_pop, seed):
        order = np.argsort(users, kind="stable")
        self.inverse = np.argsort(order)
        uu, counts = np.unique(users[order], return_counts=True)
        self.candidates = candidates[order].astype(np.int32, copy=False)
        self.cb = np.r_[0, np.cumsum(counts)]
        h = [row(source, u) for u in uu]
        self.hb = np.r_[0, np.cumsum([len(r) for r in h])]
        self.history = np.concatenate(h)
        self.histlen = np.repeat(np.diff(self.hb), np.diff(self.hb)).astype(np.float32)
        self.nt = len(target_pop)
        self.hash_order = np.random.default_rng(seed + 42003).permutation(self.nt).astype(np.int32)
        self.pop_order = np.empty(self.nt, dtype=np.int32)
        self.pop_order[np.lexsort((self.hash_order, target_pop))] = np.arange(self.nt)

    def features(self, graph, device):
        h = self.history
        return (
            graph.ids[h],
            torch.as_tensor(graph.strength[h], device=device),
            torch.as_tensor(graph.support[h], device=device),
            torch.as_tensor(self.histlen, device=device),
        )

    @torch.no_grad()
    def evaluate(self, model, features):
        ids, strength, support, lens = features
        model.eval()
        weights, _ = model(strength, support, lens)
        w = weights.cpu().numpy()
        ranks = []
        for b in range(len(self.cb) - 1):
            c = self.candidates[self.cb[b] : self.cb[b + 1]]
            sl = slice(self.hb[b], self.hb[b + 1])
            mass = np.bincount(ids[sl].ravel(), w[sl].ravel(), minlength=self.nt + 1)[: self.nt]
            denom = mass.sum()
            if denom > 0:
                mass = np.round(mass / denom, 8)
            ranks.append(ranks_for(c, mass, self.pop_order))
        return rank_metrics(np.concatenate(ranks))

    @torch.no_grad()
    def score(self, graph, model, device):
        ids, strength, support, lens = self.features(graph, device)
        weights, _ = model(strength, support, lens)
        weights = weights.cpu().numpy()
        active = (strength > 0).any(1).cpu().numpy()
        prior = self.pop_order.astype(np.float64) / max(1, self.nt - 1)
        tie = self.hash_order.astype(np.float64) / max(1, self.nt - 1)
        scores = np.empty(self.candidates.shape, dtype=np.float32)
        reachable = np.empty(self.candidates.shape, dtype=bool)
        retain = np.ones(len(scores), dtype=np.float32)
        for b in range(len(self.cb) - 1):
            history = slice(self.hb[b], self.hb[b + 1])
            rows = slice(self.cb[b], self.cb[b + 1])
            candidates = self.candidates[rows]
            edges = ids[history].ravel()
            mass = np.bincount(edges, weights[history].ravel(), minlength=self.nt + 1)[: self.nt]
            links = np.bincount(edges, minlength=self.nt + 1)[: self.nt] > 0
            total = mass.sum()
            if total > 0:
                mass = np.round(mass / total, 8)
            count = active[history].sum()
            if count:
                retain[rows] = weights[history].sum(1).sum(dtype=np.float64) / count
            scores[rows] = (mass + 1e-9 * prior + 1e-12 * tie)[candidates]
            reachable[rows] = links[candidates]
        return scores[self.inverse], reachable[self.inverse], retain[self.inverse]


def train_allocator(batches, validation, features, seed, args, device):
    torch.manual_seed(seed + 30001)
    model = EvidenceAllocator().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.allocator_lr, weight_decay=1e-3)
    val = validation.evaluate(model, features)

    best, best_ep, best_state = val, 0, deepcopy(model.state_dict())
    for ep in range(1, args.allocator_epochs + 1):
        model.train()
        sum_nll, seen = 0.0, 0
        for j in np.random.default_rng(seed + 50000 + ep).permutation(len(batches)):
            b = batches[j]
            opt.zero_grad(set_to_none=True)
            loss = conditional_nll(model, b)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"allocator: nonfinite loss at epoch {ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sum_nll += loss.item() * len(b.group_user)
            seen += len(b.group_user)
        if ep % args.eval_every == 0 or ep == args.allocator_epochs:
            val = validation.evaluate(model, features)

            if val["valid_HR@10"] > best["valid_HR@10"]:
                best, best_ep, best_state = val, ep, deepcopy(model.state_dict())
            print(
                f'  allocator ep={ep} nll={sum_nll/seen:.4f} valHR={val["valid_HR@10"]:.5f}',
                flush=True,
            )
    model.load_state_dict(best_state)
    return model.eval(), best_ep
