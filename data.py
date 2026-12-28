import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DIRECTIONS = (
    "cd_movie",
    "movie_cd",
    "cell_electronic",
    "electronic_cell",
    "cloth_sport",
    "sport_cloth",
    "game_video",
    "video_game",
)


def read_pairs(path):
    rows = np.loadtxt(path, dtype=np.int64, ndmin=2, usecols=(0, 1))
    if len(rows) == 0 or rows.min() < 0:
        raise ValueError(f"Expected nonnegative user and item IDs in {path}")
    return rows


def ordered_ids(ids):
    _, first = np.unique(ids, return_index=True)
    return ids[np.sort(first)]


class Domain:
    def __init__(self, folder):
        self.folder = folder
        original = read_pairs(folder / "new_reindex.txt")
        shared = ordered_ids(read_pairs(folder / "common_new_reindex.txt")[:, 0])
        users = ordered_ids(original[:, 0])
        self.users = np.concatenate([shared, users[~np.isin(users, shared)]])
        self.items = ordered_ids(original[:, 1])
        if len(self.users) != len(users) or self.items.max() + 1 != len(self.items):
            raise ValueError(f"Invalid CDRIB mapping in {folder}")

    def interactions(self, split):
        rows = read_pairs(self.folder / f"{split}.txt")
        return np.column_stack((self.users[rows[:, 0]], self.items[rows[:, 1]]))


@dataclass
class Dataset:
    source: np.ndarray
    target: np.ndarray
    n_users: int
    n_source: int
    n_target: int
    folder: Path
    domain: Domain = None

    @classmethod
    def load(cls, root, direction):
        root = Path(root)
        folder = root / direction
        if (folder / "meta.json").is_file():
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            return cls(
                read_pairs(folder / "source_train.txt"),
                read_pairs(folder / "target_train.txt"),
                meta["n_users"],
                meta["n_source_items"],
                meta["n_target_items"],
                folder,
            )
        reverse = "_".join(reversed(direction.split("_")))
        source, target = Domain(folder), Domain(root / reverse)
        n_users = int(max(source.users.max(), target.users.max())) + 1
        return cls(
            source.interactions("train"),
            target.interactions("train"),
            n_users,
            len(source.items),
            len(target.items),
            folder,
            target,
        )

    def candidates(self, split, seed):
        shift = {"valid": 20000, "test": 10000}[split]
        rows = (
            self.domain.interactions(split)
            if self.domain
            else read_pairs(self.folder / f"target_{split}.txt")
        )
        users = rows[:, 0]
        if (
            np.intersect1d(users, self.target[:, 0]).size
            or not np.isin(users, self.source[:, 0]).all()
        ):
            raise ValueError(
                "Evaluation users must have source history and no target training interactions"
            )
        rng = np.random.default_rng(seed + shift)
        items = np.empty((len(rows), 1000), dtype=np.int64)
        items[:, 0] = rows[:, 1]
        items[:, 1:] = rng.integers(0, self.n_target, size=(len(rows), 999))
        return users, items


def metrics(scores):
    if scores.ndim != 2 or scores.shape[1] != 1000 or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores for 1,000 candidates per interaction")
    pos = scores[:, 0]
    rank = 1 + (scores[:, 1:] > pos[:, None]).sum(axis=1)
    hr = float(np.mean(rank <= 10))
    ndcg = float(np.mean(np.where(rank <= 10, 1.0 / np.log2(rank + 1), 0.0)))
    mrr = float(np.mean(1.0 / rank))
    return {"MRR": mrr, "HR@10": hr, "NDCG@10": ndcg}
