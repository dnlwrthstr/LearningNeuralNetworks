#!/usr/bin/env python3
"""Concept sheet for 01_gpt/05_words_look_at_each_other.ipynb.

Recomputes every number on the sheet from the notebook's data, seeds and hyperparameters: the bigram
baseline, the one-layer attention models with one and four heads, the raw two- and four-layer stacks
(4,000 Adam steps of 32 windows each, float32, numpy), the window-8 n-gram model (3,000 steps of 256
contexts), all scored on the shared evaluation protocol (20 batches of 64 windows of 32 characters
from the validation text, default_rng(1234)); the heads' attention by distance; the collapse of a raw
attention stack at initialization; and Example 1 by hand. Trained losses are compared with the
NOTEBOOK constants below (copied from the executed notebook, since committed notebooks carry no
outputs) within a tolerance, because BLAS differences between numpy builds change late digits;
Example 1 is checked exactly. Update the constants when the notebook's printed numbers change.

Writes 01_gpt/img/05_words_look_at_each_other.png. Training takes a few minutes on a laptop CPU. Set
CONCEPT_CACHE=<dir> to cache the computed results between runs while iterating on the layout (the
cache never goes into the repo).

Run from anywhere:  python scripts/make_gpt_05_concept_images.py
"""
import os
import pickle
from pathlib import Path

import numpy as np

from viz_style import (REPO, INK, INK2, MUTED, BLUE, BLUE_LIGHT, ORANGE, AQUA, dataset_path, new_figure, grid,
                       panel, heat)
from viz_style import save as _save

GPT = REPO / "01_gpt"

# Values printed by the executed notebook (CPU, numpy 1.26); trained quantities are compared with a tolerance.
NOTEBOOK = {
    "bigram_all": 2.4849, "bigram_7": 2.4861,
    "head1_all": 2.355, "head1_7": 2.333,
    "head4_all": 2.123, "head4_7": 2.094,
    "layers2_all": 2.019, "layers2_7": 1.979,
    "layers4_all": 2.023, "layers4_7": 1.980,
    "ngram_7": 1.956,
    "sim_raw_1": 0.431, "sim_raw_8": 0.999, "sim_res_8": 0.868,
}
TOLERANCE = 0.03
BLOCK = 32


def close(name, value, tolerance=TOLERANCE):
    expected = NOTEBOOK.get(name)
    if expected is None:
        return
    assert abs(value - expected) <= tolerance, f"{name}: computed {value:.4f}, notebook {expected:.4f}"


# ================================================================ model (as in the notebook, sections 4.3-4.8)
def softmax_rows(scores):
    shifted = scores - scores.max(axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=-1, keepdims=True)


def log_softmax(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def causal_attention(Q, K, V):
    n = Q.shape[-2]
    scores = Q @ np.swapaxes(K, -1, -2) / np.sqrt(Q.shape[-1])
    scores = np.where(np.tril(np.ones((n, n), dtype=bool)), scores, -np.inf)
    weights = softmax_rows(scores)
    return weights @ V, weights


def init_params(V, d, n_layers, T, seed, dtype=np.float32):
    g = np.random.default_rng(seed)
    p = {"E": g.normal(0.0, 1.0, size=(V, d)), "P": g.normal(0.0, 0.1, size=(T, d)),
         "W_out": g.normal(0.0, 1.0, size=(d, V)) / np.sqrt(d), "b_out": np.zeros(V)}
    for layer in range(n_layers):
        for name in ("W_Q", "W_K", "W_V", "W_O"):
            p[f"layer{layer}.{name}"] = g.normal(0.0, 1.0, size=(d, d)) / np.sqrt(d)
    return {k: v.astype(dtype) for k, v in p.items()}


def n_layers_of(p):
    return sum(1 for k in p if k.endswith(".W_Q"))


def split_heads(Z, h):
    B, T, d = Z.shape
    return Z.reshape(B, T, h, d // h).transpose(0, 2, 1, 3)


def merge_heads(Z):
    B, h, T, dh = Z.shape
    return Z.transpose(0, 2, 1, 3).reshape(B, T, h * dh)


def layer_forward(X, p, layer, h):
    Q, K, V = (split_heads(X @ p[f"layer{layer}.{n}"], h) for n in ("W_Q", "W_K", "W_V"))
    out, A = causal_attention(Q, K, V)
    O = merge_heads(out)
    return O @ p[f"layer{layer}.W_O"], dict(X=X, Q=Q, K=K, V=V, A=A, O=O)


def forward(p, tokens, h):
    X = p["E"][tokens] + p["P"][:tokens.shape[1]]
    caches = []
    for layer in range(n_layers_of(p)):
        X, c = layer_forward(X, p, layer, h)
        caches.append(c)
    return X @ p["W_out"] + p["b_out"], dict(layers=caches, X_final=X, tokens=tokens)


def backward(p, cache, logits, targets):
    B, T = targets.shape
    V = logits.shape[-1]
    g = {}
    gl = softmax_rows(logits)
    gl[np.arange(B)[:, None], np.arange(T)[None, :], targets] -= 1.0
    gl /= B * T
    Xf = cache["X_final"]
    d = Xf.shape[-1]
    g["W_out"] = Xf.reshape(-1, d).T @ gl.reshape(-1, V)
    g["b_out"] = gl.sum(axis=(0, 1))
    gX = gl @ p["W_out"].T
    for layer in reversed(range(n_layers_of(p))):
        c = cache["layers"][layer]
        h, dh = c["Q"].shape[1], c["Q"].shape[3]
        g[f"layer{layer}.W_O"] = c["O"].reshape(-1, d).T @ gX.reshape(-1, d)
        gO = split_heads(gX @ p[f"layer{layer}.W_O"].T, h)
        gA = gO @ np.swapaxes(c["V"], -1, -2)
        gV = np.swapaxes(c["A"], -1, -2) @ gO
        gS = c["A"] * (gA - (gA * c["A"]).sum(axis=-1, keepdims=True)) / np.sqrt(dh)
        gQ, gK = gS @ c["K"], np.swapaxes(gS, -1, -2) @ c["Q"]
        Xflat = c["X"].reshape(-1, d)
        new_gX = np.zeros_like(c["X"])
        for name, gh in (("W_Q", gQ), ("W_K", gK), ("W_V", gV)):
            gm = merge_heads(gh).reshape(-1, d)
            g[f"layer{layer}.{name}"] = Xflat.T @ gm
            new_gX += (gm @ p[f"layer{layer}.{name}"].T).reshape(B, T, d)
        gX = new_gX
    g["P"] = np.zeros_like(p["P"])
    g["P"][:T] = gX.sum(axis=0)
    g["E"] = np.zeros_like(p["E"])
    np.add.at(g["E"], cache["tokens"].ravel(), gX.reshape(-1, d))
    return g


def adam_init(p):
    return {"m": {k: np.zeros_like(v) for k, v in p.items()}, "v": {k: np.zeros_like(v) for k, v in p.items()}, "t": 0}


def adam_update(p, g, s, lr, b1=0.9, b2=0.999, eps=1e-8):
    s["t"] += 1
    for k in p:
        s["m"][k] = b1 * s["m"][k] + (1 - b1) * g[k]
        s["v"][k] = b2 * s["v"][k] + (1 - b2) * g[k] ** 2
        m_hat = s["m"][k] / (1 - b1 ** s["t"])
        v_hat = s["v"][k] / (1 - b2 ** s["t"])
        p[k] -= (lr * m_hat / (np.sqrt(v_hat) + eps)).astype(p[k].dtype)


def mean_pairwise_cosine(X):
    unit = X / np.linalg.norm(X, axis=-1, keepdims=True)
    sim = unit @ np.swapaxes(unit, -1, -2)
    T = X.shape[1]
    return float(((sim.sum(axis=(1, 2)) - T) / (T * (T - 1))).mean())


# ================================================================ compute
def compute():
    text = dataset_path(GPT, "tinyshakespeare.txt").read_text(encoding="utf-8")
    chars = sorted(set(text))
    V = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=np.int64)
    split_at = int(0.9 * len(data))
    train_data, val_data = data[:split_at], data[split_at:]

    def get_batch(source, batch_size, generator, T=BLOCK):
        starts = generator.integers(0, len(source) - T - 1, size=batch_size)
        offsets = np.arange(T)
        return source[starts[:, None] + offsets], source[starts[:, None] + offsets + 1]

    eval_rng = np.random.default_rng(1234)
    batches = [get_batch(val_data, 64, eval_rng) for _ in range(20)]
    eval_x = np.concatenate([x for x, _ in batches])
    eval_y = np.concatenate([y for _, y in batches])

    counts = np.ones((V, V))
    np.add.at(counts, (train_data[:-1], train_data[1:]), 1)
    bigram_lp = np.log(counts / counts.sum(axis=1, keepdims=True))
    bigram = -bigram_lp[eval_x, eval_y]

    def protocol(p, h):
        out = []
        for x, y in batches:
            lp = log_softmax(forward(p, x, h)[0])
            out.append(-np.take_along_axis(lp, y[..., None], axis=-1)[..., 0])
        return np.concatenate(out)

    def train(h, n_layers, steps=4000, lr=3e-3, batch_size=32, seed=0):
        p = init_params(V, 64, n_layers, BLOCK, seed)
        s = adam_init(p)
        g = np.random.default_rng(seed + 100)
        for _ in range(steps):
            x, y = get_batch(train_data, batch_size, g)
            logits, cache = forward(p, x, h)
            adam_update(p, backward(p, cache, logits, y), s, lr)
        return p

    losses = {"bigram": bigram}
    models = {}
    for key, h, n_layers in (("head1", 1, 1), ("head4", 4, 1), ("layers2", 4, 2), ("layers4", 4, 4)):
        models[key] = train(h, n_layers)
        losses[key] = protocol(models[key], h)
        print("trained", key)

    # n-gram, window 8 (Section 4.10)
    k, de, H = 8, 16, 128
    g = np.random.default_rng(0)
    q = {"C": g.normal(0.0, 1.0, size=(V, de)), "W1": g.normal(0.0, 1.0, size=(k * de, H)) / np.sqrt(k * de),
         "b1": np.zeros(H), "W2": g.normal(0.0, 0.1, size=(H, V)) / np.sqrt(H), "b2": np.zeros(V)}
    q = {name: v.astype(np.float32) for name, v in q.items()}

    def ngram_forward(ctx):
        e = q["C"][ctx].reshape(len(ctx), -1)
        a = np.tanh(e @ q["W1"] + q["b1"])
        return a @ q["W2"] + q["b2"], e, a

    s = adam_init(q)
    g = np.random.default_rng(100)
    for _ in range(3000):
        starts = g.integers(0, len(train_data) - k - 1, size=256)
        ctx = train_data[starts[:, None] + np.arange(k)]
        y = train_data[starts + k]
        logits, e, a = ngram_forward(ctx)
        gl = softmax_rows(logits)
        gl[np.arange(len(y)), y] -= 1.0
        gl /= len(y)
        grads = {"W2": a.T @ gl, "b2": gl.sum(axis=0)}
        gp = (gl @ q["W2"].T) * (1.0 - a ** 2)
        grads["W1"] = e.T @ gp
        grads["b1"] = gp.sum(axis=0)
        grads["C"] = np.zeros_like(q["C"])
        np.add.at(grads["C"], ctx.ravel(), (gp @ q["W1"].T).reshape(-1, de))
        adam_update(q, grads, s, 3e-3)
    ngram = np.full(eval_x.shape, np.nan)
    for t in range(k - 1, BLOCK):
        ctx = eval_x[:, t - k + 1:t + 1]
        ngram[:, t] = -log_softmax(ngram_forward(ctx)[0])[np.arange(len(ctx)), eval_y[:, t]]
    losses["ngram"] = ngram
    print("trained ngram")

    # heads' attention by distance (Section 5.4)
    _, cache = forward(models["head4"], eval_x, 4)
    last_row = cache["layers"][0]["A"][:, :, -1, :]
    offset_profile = last_row[:, :, ::-1].mean(axis=0)

    # collapse at initialization (Section 4.13)
    deep = init_params(V, 64, 8, BLOCK, seed=0, dtype=np.float64)
    X_raw = deep["E"][eval_x[:64]] + deep["P"]
    X_res = X_raw.copy()
    sim_raw, sim_res = [mean_pairwise_cosine(X_raw)], [mean_pairwise_cosine(X_res)]
    for layer in range(8):
        X_raw, _ = layer_forward(X_raw, deep, layer, 4)
        update, _ = layer_forward(X_res, deep, layer, 4)
        X_res = X_res + update
        sim_raw.append(mean_pairwise_cosine(X_raw))
        sim_res.append(mean_pairwise_cosine(X_res))

    summary = {key: (float(np.nanmean(v)), float(np.nanmean(v[:, 7:]))) for key, v in losses.items()}
    return dict(summary=summary, offset_profile=offset_profile, sim_raw=sim_raw, sim_res=sim_res,
                n_params={key: int(sum(v.size for v in p.values())) for key, p in models.items()},
                n_params_ngram=int(sum(v.size for v in q.values())))


def cached(compute_fn):
    cache_dir = os.environ.get("CONCEPT_CACHE")
    if not cache_dir:
        return compute_fn()
    path = Path(cache_dir) / "gpt_05.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    result = compute_fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(result))
    return result


# ================================================================ sheet
def sheet():
    r = cached(compute)
    S = r["summary"]
    for key in ("bigram", "head1", "head4", "layers2", "layers4"):
        close(f"{key}_all", S[key][0])
        close(f"{key}_7", S[key][1])
    close("ngram_7", S["ngram"][1])
    close("sim_raw_1", r["sim_raw"][1], 0.01)
    close("sim_raw_8", r["sim_raw"][8], 0.01)
    close("sim_res_8", r["sim_res"][8], 0.01)

    # Example 1, exact
    Q = np.array([[1.0, 0.0], [0.0, 2.0], [2.0, 1.0]])
    K = np.array([[2.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    Vv = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    out, A = causal_attention(Q, K, Vv)
    assert np.allclose(np.round(A, 3), [[1, 0, 0], [0.196, 0.804, 0], [0.620, 0.306, 0.074]])
    assert np.allclose(np.round(out[2], 3), [0.694, 0.380])

    fig = new_figure("Words look at each other",
                     "Causal self-attention: each character weighs every earlier one by content — "
                     f"one layer, four heads: {S['head4'][0]:.2f} nats per character (bigram {S['bigram'][0]:.2f})")
    gs = grid(fig)

    panel(fig.add_subplot(gs[0, 0]), "Weights computed, not stored", [
        r"$\mathbf{q}_t = \mathbf{x}_t W_Q,\ \ \mathbf{k}_s = \mathbf{x}_s W_K,\ \ \mathbf{v}_s = \mathbf{x}_s W_V$",
        r"$a_{ts} = \mathrm{softmax}_{s \leq t}\left(\mathbf{q}_t\cdot\mathbf{k}_s / \sqrt{d_k}\right)$",
        "",
        r"$\mathbf{o}_t = \sum_{s \leq t}\ a_{ts}\,\mathbf{v}_s$",
        "",
        "",
        r"causal mask: $s > t$ gets $-\infty$, so weight 0",
        r"$\mathbf{x}_t = E[\mathrm{token}_t] + P[t]$: positions break",
        r"attention's blindness to order",
        "",
        r"parameters $4d^2$ for any context; only $P$ grows ($T d$)",
        r"backward: $G_S = A \odot (G_A - \Sigma\, G_A \odot A)$",
    ], fontsize=11.5, spacing=0.083)

    heat(fig.add_subplot(gs[0, 1]), A, ["t", "h", "e"], ["t", "h", "e"],
         "Example 1: causal weights by hand", "query (position t)", "key (position s)",
         labels=[[f"{v:.3f}" if v > 0 else "0" for v in row] for row in A], vmax=1.0, fontsize=12)

    ax = fig.add_subplot(gs[0, 2])
    keys = ["bigram", "head1", "head4", "layers2", "layers4", "ngram"]
    labels = ["bigram", "attn\n1 head", "attn\n4 heads", "attn\n2 layers", "attn\n4 layers", "n-gram\nwindow 8"]
    values = [S[k][1] for k in keys]
    colors = [MUTED, BLUE_LIGHT, BLUE, ORANGE, ORANGE, AQUA]
    ax.bar(range(len(values)), values, color=colors, zorder=2)
    for i, v in enumerate(values):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=9.5, color=INK)
    ax.set_xticks(range(len(values)), labels, fontsize=9)
    ax.set_ylim(1.8, max(values) + 0.12)
    ax.set_ylabel("loss, positions 7–31 (axis from 1.8)")
    ax.set_title("Shared protocol, full-context positions")
    ax.grid(axis="y", zorder=0)

    ax = fig.add_subplot(gs[1, 0])
    offsets = np.arange(BLOCK)
    for head, color in zip(range(4), [BLUE, ORANGE, AQUA, MUTED]):
        ax.plot(offsets, r["offset_profile"][head], "o-", markersize=2.5, color=color, linewidth=1.6,
                label=f"head {head}")
    ax.axvspan(-0.5, 7.5, color=ORANGE, alpha=0.08)
    ax.text(3.5, 0.04, "n-gram's\nwindow", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=9, color=INK2)
    ax.set_yscale("log")
    ax.set_xlabel("characters back (offset t − s)")
    ax.set_ylabel("mean attention weight (log)")
    ax.set_title("A soft window, learned per head")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9, ncol=2)

    ax = fig.add_subplot(gs[1, 1])
    depths = np.arange(len(r["sim_raw"]))
    ax.plot(depths, r["sim_raw"], "o-", color=ORANGE, linewidth=2, label="raw: X ← Attn(X)")
    ax.plot(depths, r["sim_res"], "s-", color=BLUE, linewidth=2, label="residual: X ← X + Attn(X)")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("attention layers stacked (at initialization)")
    ax.set_ylabel("cosine similarity between positions")
    ax.set_title("Raw stacks blur the positions together")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=9.5)

    panel(fig.add_subplot(gs[1, 2]), "What the numbers say", [
        f"uniform {np.log(65):.3f} · bigram {S['bigram'][0]:.3f} (all positions)",
        f"attention, 1 head {S['head1'][0]:.3f} → 4 heads {S['head4'][0]:.3f}",
        f"   same {r['n_params']['head4']:,} parameters",
        "",
        f"positions 7–31: 4 heads {S['head4'][1]:.3f}, n-gram {S['ngram'][1]:.3f}",
        r"   the n-gram's hidden layer combines characters;",
        r"   attention only weighs fixed per-character votes",
        "",
        f"raw stacks: 2 layers {S['layers2'][1]:.3f}, 4 layers {S['layers4'][1]:.3f}",
        r"→ notebook 06: MLP after attention, residuals, norm",
    ], fontsize=11, spacing=0.083)

    _save(fig, folder=GPT / "img", name="05_words_look_at_each_other.png")


if __name__ == "__main__":
    sheet()
