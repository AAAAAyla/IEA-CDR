from dataclasses import dataclass
from operator import index

import numpy as np
from scipy import sparse


def matrix(u, i, shape):
    a = sparse.csr_matrix((np.ones(len(u), dtype=np.float32), (u, i)), shape=shape)
    a.sum_duplicates()
    a.data[:] = 1
    a.sort_indices()
    return a


def row(a, u):
    return a.indices[a.indptr[u] : a.indptr[u + 1]]


@dataclass
class Bridge:

    ids: np.ndarray
    strength: np.ndarray
    support: np.ndarray
    n_target: int


def _binary_csr(x, name):
    if not sparse.issparse(x) or x.format != "csr" or x.ndim != 2:
        raise TypeError(f"{name} must be a two-dimensional SciPy CSR matrix/array")
    if not np.isfinite(x.data).all():
        raise ValueError(f"{name} contains a nonfinite interaction")
    x = sparse.csr_matrix(x, copy=True)
    x.eliminate_zeros()
    x.data = np.ones(x.nnz, dtype=np.float64)
    x.sum_duplicates()
    x.data.fill(1.0)
    return x


def _binary_pair(s, t):
    s, t = _binary_csr(s, "S"), _binary_csr(t, "T")
    if s.shape[0] != t.shape[0]:
        raise ValueError("S and T must have the same number of aligned user rows")
    return s, t


def _best(ids, scores, k):
    chosen = np.flatnonzero(scores > 0)
    if chosen.size > k:
        positive = scores[chosen]
        cutoff = np.partition(positive, positive.size - k)[-k]
        above = chosen[positive > cutoff]
        tied = chosen[positive == cutoff]
        chosen = np.concatenate((above, tied[: k - above.size]))
    return chosen[np.lexsort((ids[chosen], -scores[chosen]))]


def build_bridge(S, T, *, topk=256, shrink=5.0) -> Bridge:
    topk = index(topk)
    shrink = float(shrink)
    if topk < 0 or not np.isfinite(shrink) or shrink < 0:
        raise ValueError("topk must be nonnegative and shrink finite and nonnegative")
    s, t = _binary_pair(S, T)
    n_source, n_target = s.shape[1], t.shape[1]
    if n_target > np.iinfo(np.int32).max:
        raise ValueError("target padding ID does not fit int32")
    shape = (n_source + 1, topk)
    bridge = Bridge(
        np.full(shape, n_target, dtype=np.int32),
        np.zeros(shape, dtype=np.float32),
        np.zeros(shape, dtype=np.float32),
        int(n_target),
    )
    if not topk or not s.nnz or not t.nnz:
        return bridge

    a = np.diff(s.indptr).astype(np.float64)
    b = np.diff(t.indptr).astype(np.float64)
    pairs = a * b
    w = np.divide(1.0, np.sqrt(pairs), out=np.zeros_like(pairs), where=pairs > 0)
    st = s.T.tocsr()
    row_mass = st @ (w * b)
    col_mass = t.T @ (w * a)
    total = row_mass.sum()
    if total == 0:
        return bridge

    block_rows = max(1, min(256, (1 << 20) // n_target))
    for lo in range(0, n_source, block_rows):
        block = st[lo : lo + block_rows]
        raw = block @ t
        if not raw.nnz:
            continue
        block.data = w[block.indices]
        joint = block @ t
        raw.sort_indices()
        joint.sort_indices()
        for local in range(block.shape[0]):
            begin, end = raw.indptr[local : local + 2]
            if begin == end:
                continue
            i = lo + local
            ids = raw.indices[begin:end]
            counts = raw.data[begin:end]
            lift = joint.data[begin:end] * total / (row_mass[i] * col_mass[ids])
            independent = lift <= 1.0 + 32.0 * np.finfo(np.float64).eps
            scores = (np.log(lift) * (counts / (counts + shrink))).astype(np.float32)
            scores[independent] = 0
            take = _best(ids, scores, topk)
            bridge.ids[i, : take.size] = ids[take]
            bridge.strength[i, : take.size] = scores[take]
            bridge.support[i, : take.size] = counts[take]
    return bridge
