import itertools
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import metrics


class BPRMF(nn.Module):
    def __init__(self, n_users, n_items, dim=128):
        super().__init__()
        self.u = nn.Embedding(n_users, dim)
        self.v = nn.Embedding(n_items, dim)
        nn.init.normal_(self.u.weight, std=0.01)
        nn.init.normal_(self.v.weight, std=0.01)

    def score(self, users, items):
        return (self.u(users)[:, None, :] * self.v(items)).sum(-1)


def train_bprmf(u, i, n_users, n_items, epochs, dim, lr, batch, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = device
    model = BPRMF(n_users, n_items, dim).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    u_t = torch.as_tensor(u, dtype=torch.long, device=dev)
    i_t = torch.as_tensor(i, dtype=torch.long, device=dev)
    for _ in range(epochs):
        perm = rng.permutation(len(u_t))
        for s in range(0, len(u_t), batch):
            idx = torch.as_tensor(perm[s : s + batch], dtype=torch.long, device=dev)
            uu = u_t[idx]
            pp = i_t[idx]
            nn_ = torch.randint(0, n_items, (len(uu),), device=dev)
            eu = model.u(uu)
            ep_ = model.v(pp)
            en = model.v(nn_)
            loss = -F.logsigmoid((eu * ep_).sum(1) - (eu * en).sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


class RetrievalProjection(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.Wq = nn.Linear(dim, dim, bias=False)
        self.Wk = nn.Linear(dim, dim, bias=False)
        self.Wv = nn.Linear(dim, dim, bias=False)
        for lin in (self.Wq, self.Wk, self.Wv):
            with torch.no_grad():
                lin.weight.copy_(torch.eye(dim))

    def query(self, x):
        return self.Wq(x)

    def keys(self, x):
        return self.Wk(x)

    def values(self, x):
        return self.Wv(x)


def zscore(a):
    return (a - a.mean(axis=1, keepdims=True)) / (a.std(axis=1, keepdims=True) + 1e-8)


def retrieve(proj, source, target, shared, users, k=50, tau=0.1):
    dev = source.u.weight.device
    q = proj.query(source.u.weight[torch.as_tensor(users, device=dev)])
    keys = proj.keys(source.u.weight[shared])
    vals = proj.values(target.u.weight[shared])
    q = F.normalize(q, dim=1)
    keys = F.normalize(keys, dim=1)
    with torch.no_grad():
        sim = q @ keys.T / tau
        topv, topi = torch.topk(sim, k, dim=1)
        a = torch.softmax(topv, dim=1)
        r = torch.einsum("uk,ukd->ud", a, vals[topi])
    return r


def retrieval_scores(proj, source, target, shared, users, candidates, k=50, tau=0.1):
    dev = source.u.weight.device
    r = retrieve(proj, source, target, shared, users, k, tau)
    item_emb = target.v.weight
    out = []
    with torch.no_grad():
        for s in range(0, len(users), 256):
            cc = torch.as_tensor(candidates[s : s + 256], device=dev)
            out.append(torch.einsum("bkd,bd->bk", item_emb[cc], r[s : s + 256]).cpu().numpy())
    return np.concatenate(out, axis=0)


def bprmf_scores(model, users, candidates, offset):
    dev = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for s in range(0, len(users), 512):
            uu = torch.as_tensor(users[s : s + 512], device=dev)
            cc = torch.as_tensor(candidates[s : s + 512] + offset, device=dev)
            out.append(model.score(uu, cc).cpu().numpy())
    return np.concatenate(out, axis=0)


def train_retrieval(
    source, target, shared, shared_np, target_train_u, target_train_i, val_u, val_c, args
):
    dev = source.u.weight.device
    proj = RetrievalProjection(source.u.weight.shape[1]).to(dev)
    opt = torch.optim.Adam(proj.parameters(), lr=args.retrieval_lr)
    mask = np.isin(target_train_u, shared_np)
    pu = target_train_u[mask]
    pi = target_train_i[mask]
    if len(pu) > 120000:
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(pu), 120000, replace=False)
        pu, pi = pu[idx], pi[idx]
    src_pos = {int(u): j for j, u in enumerate(shared_np)}
    target_items = int(target.v.num_embeddings)
    best_state = None
    best_hr = -1.0
    best_ep = 0
    for ep in range(1, args.retrieval_epochs + 1):
        perm = np.random.default_rng(args.seed + ep).permutation(len(pu))
        for s in range(0, len(pu), args.batch):
            idx = perm[s : s + args.batch]
            users = pu[idx]
            pos = pi[idx]
            neg = np.random.default_rng(args.seed + ep + s).integers(0, target_items, size=len(pos))
            q = proj.query(source.u.weight[torch.as_tensor(users, device=dev)])
            keys = proj.keys(source.u.weight[shared])
            vals = proj.values(target.u.weight[shared])
            q = F.normalize(q, dim=1)
            keys = F.normalize(keys, dim=1)
            sim = q @ keys.T / args.tau
            rows = torch.arange(len(users), device=dev)
            self_pos = torch.as_tensor([src_pos[int(u)] for u in users], device=dev)
            sim[rows, self_pos] = -1e9
            topv, topi = torch.topk(sim, args.retrieval_k, dim=1)
            a = torch.softmax(topv, dim=1)
            r = torch.einsum("uk,ukd->ud", a, vals[topi])
            ep_ = target.v.weight[torch.as_tensor(pos, device=dev)]
            en_ = target.v.weight[torch.as_tensor(neg, device=dev)]
            loss = -F.logsigmoid((r * ep_).sum(1) - (r * en_).sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep % 5 == 0 or ep == args.retrieval_epochs:
            val_scores = retrieval_scores(
                proj, source, target, shared, val_u, val_c, args.retrieval_k, args.tau
            )
            m = metrics(val_scores)
            print(f"retrieval epoch={ep} val={m}", flush=True)
            if m["HR@10"] > best_hr:
                best_hr = m["HR@10"]
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in proj.state_dict().items()}
    if best_state is not None:
        proj.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    return proj, best_ep, best_hr


@torch.no_grad()
def learned_attention_features(
    proj, source, target, shared_t, users, candidates, device, k=50, tau=0.1
):
    uniq, inv = np.unique(users, return_inverse=True)
    shared_dev = shared_t.to(device)
    q = F.normalize(proj.query(source.u.weight[torch.as_tensor(uniq, device=device)]), dim=1)
    keys = F.normalize(proj.keys(source.u.weight[shared_dev]), dim=1)
    vals = proj.values(target.u.weight[shared_dev])
    with torch.no_grad():
        sim = q @ keys.T / tau
        topv, topi = torch.topk(sim, k, dim=1)
        alpha = torch.softmax(topv, dim=1)
        r = torch.einsum("uk,ukd->ud", alpha, vals[topi])
        entropy = -(alpha * torch.log(alpha.clamp_min(1e-10))).sum(dim=1)
        conf = (1.0 - entropy / math.log(k)).cpu().numpy()
        amax = alpha.max(dim=1).values.cpu().numpy()
        scores = []
        for s in range(0, len(users), 256):
            cc = torch.as_tensor(candidates[s : s + 256], device=device)
            uu = torch.as_tensor(inv[s : s + 256], device=device)
            scores.append(torch.einsum("bkd,bd->bk", target.v.weight[cc], r[uu]).cpu().numpy())
    feat = {
        "conf": conf[inv],
        "amax": amax[inv],
    }
    return np.concatenate(scores, axis=0), feat


def base_fusion(zc, zb):
    best = None
    for lam in [i / 10 for i in range(11)]:
        m = metrics(lam * zc + (1 - lam) * zb)
        if best is None or m["HR@10"] > best[0]:
            best = (m["HR@10"], lam, m)
    return best


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def item_gates():
    gates = []
    for w0, w1 in itertools.product([-1, 0, 1], [0, 1, 2]):
        gates.append(("item", {"w0": w0, "w1": w1}))
    for w0, w1, w2 in itertools.product([-1, 0, 1], [0, 1, 2], [-1, 0, 1]):
        gates.append(("user_item", {"w0": w0, "w1": w1, "w2": w2}))
    for w0, w1, w2, w3 in itertools.product([-1, 0, 1], [0, 1, 2], [-1, 0, 1], [-1, 0, 1]):
        gates.append(("user_item_inter", {"w0": w0, "w1": w1, "w2": w2, "w3": w3}))
    for w1, w2, w3 in itertools.product([-1, 0, 1], [0, 1], [0, 1]):
        gates.append(("amax_item", {"w1": w1, "w2": w2, "w3": w3}))
    return gates


def eval_item_gate(feat, pop, name, p):
    c = feat["conf"][:, None]
    am = feat["amax"][:, None]
    if name == "item":
        g = sigmoid(p["w0"] + p["w1"] * pop)
    elif name == "user_item":
        g = sigmoid(p["w0"] + p["w1"] * c + p["w2"] * pop)
    elif name == "user_item_inter":
        g = sigmoid(p["w0"] + p["w1"] * c + p["w2"] * pop + p["w3"] * c * pop)
    elif name == "amax_item":
        base = c * pop
        g = sigmoid(p["w1"] * am + p["w2"] * base + p["w3"] * am * pop)
    else:
        raise ValueError(name)
    return g


def select_gate(zc, zb, feat, pop):
    _, lam, _ = base_fusion(zc, zb)

    best_item = None
    for name, p in item_gates():
        gv = eval_item_gate(feat, pop, name, p)
        m = metrics(gv * zc + (1 - gv) * zb)
        if best_item is None or m["HR@10"] > best_item[0]:
            best_item = (m["HR@10"], name, p, m)
    _, iname, ip, _ = best_item

    giv = eval_item_gate(feat, pop, iname, ip)
    best_shrunk = None
    for eta in [0.0, 0.25, 0.5, 0.75, 1.0]:
        gate = (1 - eta) * lam + eta * giv
        m = metrics(gate * zc + (1 - gate) * zb)
        if best_shrunk is None or m["HR@10"] > best_shrunk[0]:
            best_shrunk = (m["HR@10"], eta, m)
    _, eta, selected_metrics = best_shrunk

    selection = {
        "gate": iname,
        "gate_params": ip,
        "eta": eta,
        "lambda": lam,
    }
    return selection, selected_metrics
