#!/usr/bin/env python3
"""Concept sheet for 01_gpt/06_the_whole_machine.ipynb.

Recomputes every number on the sheet from the notebook's data, seeds and hyperparameters: the
shared evaluation protocol (20 batches of 64 validation windows, seed 1234), the uniform and bigram
baselines, the main GPT (2 blocks, d_model 64, 4 heads, context 32, 3,000 AdamW steps of 64 windows
in float32), the five ablations (1,000 steps of 32 windows each), the loss by position, the
gradient check of the whole model, the KV-cache check, and the parameter formulas. The model code
is a copy of the notebook's numpy code. CPU numpy is deterministic on one machine, but BLAS
libraries can change late digits, so trained quantities are checked against the NOTEBOOK constants
below within a tolerance; closed-form values are checked exactly. The constants are copied from
the notebook's printed output because committed notebooks carry no outputs: update them when the
notebook's printed numbers change.

Writes 01_gpt/img/06_the_whole_machine.png. Numpy only; training takes a few minutes on a laptop CPU.
Set CONCEPT_CACHE=<dir> to cache the computed results between runs while iterating on the layout
(the cache never goes into the repo).

Run from anywhere:  python scripts/make_gpt_06_concept_images.py
"""
import math
import os
import pickle
from pathlib import Path

import numpy as np

from viz_style import (REPO, INK, INK2, MUTED, BLUE, BLUE_LIGHT, ORANGE, AQUA, dataset_path, new_figure, grid, panel)
from viz_style import save as _save

GPT_FOLDER = REPO / "01_gpt"

# Values printed by the notebook (CPU run, numpy 1.26); trained quantities are compared with a tolerance.
NOTEBOOK = {
    "uniform": 4.1744, "bigram": 2.4849, "unigram": 3.3488, "gpt": 1.7493,
    "abl_full": 2.0188, "abl_no_mlp": 2.0418, "abl_no_res": 3.3478, "abl_1block": 2.0052, "abl_05": 2.1125,
    "main_no_mlp": 1.8560, "main_1block": 1.7877,
}
TOLERANCE = 0.02

# ================================================================ the notebook's model, copied
GELU_C = math.sqrt(2.0 / math.pi)


def layer_norm_forward(x, gamma, beta, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = (x - mean) * inv_std
    return x_hat * gamma + beta, (x_hat, inv_std, gamma)


def layer_norm_backward(dout, cache):
    x_hat, inv_std, gamma = cache
    d = x_hat.shape[-1]
    dgamma = (dout * x_hat).reshape(-1, d).sum(axis=0)
    dbeta = dout.reshape(-1, d).sum(axis=0)
    g = dout * gamma
    dx = inv_std * (g - g.mean(axis=-1, keepdims=True) - x_hat * (g * x_hat).mean(axis=-1, keepdims=True))
    return dx, dgamma, dbeta


def gelu_forward(z):
    t = np.tanh(GELU_C * (z + 0.044715 * z * z * z))
    return 0.5 * z * (1.0 + t), (z, t)


def gelu_backward(dout, cache):
    z, t = cache
    du_dz = GELU_C * (1.0 + 3 * 0.044715 * z * z)
    return dout * (0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * du_dz)


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def split_heads(m, n_heads):
    B, T, d = m.shape
    return m.reshape(B, T, n_heads, d // n_heads).transpose(0, 2, 1, 3)


def merge_heads(m):
    B, h, T, d_head = m.shape
    return m.transpose(0, 2, 1, 3).reshape(B, T, h * d_head)


def attention_forward(x, W_Q, W_K, W_V, W_O, n_heads):
    B, T, d = x.shape
    d_head = d // n_heads
    q, k, v = split_heads(x @ W_Q, n_heads), split_heads(x @ W_K, n_heads), split_heads(x @ W_V, n_heads)
    scores = q @ k.transpose(0, 1, 3, 2) / math.sqrt(d_head)
    scores = np.where(np.tril(np.ones((T, T), dtype=bool)), scores, -np.inf)
    weights = softmax(scores)
    merged = merge_heads(weights @ v)
    return merged @ W_O, {"x": x, "q": q, "k": k, "v": v, "weights": weights, "merged": merged}


def attention_backward(dout, cache, W_Q, W_K, W_V, W_O, n_heads):
    x, q, k, v, weights = cache["x"], cache["q"], cache["k"], cache["v"], cache["weights"]
    B, T, d = x.shape
    d_head = d // n_heads
    dW_O = cache["merged"].reshape(-1, d).T @ dout.reshape(-1, d)
    d_heads = split_heads(dout @ W_O.T, n_heads)
    d_weights = d_heads @ v.transpose(0, 1, 3, 2)
    dv = weights.transpose(0, 1, 3, 2) @ d_heads
    d_scores = weights * (d_weights - (d_weights * weights).sum(axis=-1, keepdims=True))
    d_scores = d_scores / math.sqrt(d_head)
    dq = merge_heads(d_scores @ k).reshape(-1, d)
    dk = merge_heads(d_scores.transpose(0, 1, 3, 2) @ q).reshape(-1, d)
    dv = merge_heads(dv).reshape(-1, d)
    x_flat = x.reshape(-1, d)
    dx = (dq @ W_Q.T + dk @ W_K.T + dv @ W_V.T).reshape(B, T, d)
    return dx, x_flat.T @ dq, x_flat.T @ dk, x_flat.T @ dv, dW_O


def init_gpt(config, seed=0):
    r = np.random.default_rng(seed)
    V, d, T, L = config["vocab_size"], config["d_model"], config["block_size"], config["n_layers"]
    std = 0.02
    residual_std = 0.02 / math.sqrt(2 * L)
    params = {"wte": r.normal(0, std, (V, d)), "wpe": r.normal(0, std, (T, d))}
    for l in range(L):
        params[f"{l}.ln1_g"] = np.ones(d)
        params[f"{l}.ln1_b"] = np.zeros(d)
        params[f"{l}.W_Q"] = r.normal(0, std, (d, d))
        params[f"{l}.W_K"] = r.normal(0, std, (d, d))
        params[f"{l}.W_V"] = r.normal(0, std, (d, d))
        params[f"{l}.W_O"] = r.normal(0, residual_std, (d, d))
        if config.get("mlp", True):
            params[f"{l}.ln2_g"] = np.ones(d)
            params[f"{l}.ln2_b"] = np.zeros(d)
            params[f"{l}.W1"] = r.normal(0, std, (d, 4 * d))
            params[f"{l}.b1"] = np.zeros(4 * d)
            params[f"{l}.W2"] = r.normal(0, residual_std, (4 * d, d))
            params[f"{l}.b2"] = np.zeros(d)
    params["lnf_g"] = np.ones(d)
    params["lnf_b"] = np.zeros(d)
    params["W_head"] = r.normal(0, std, (d, V))
    params["b_head"] = np.zeros(V)
    return params


def log_softmax(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def cross_entropy(logits, targets):
    log_probs = log_softmax(logits)
    return -np.take_along_axis(log_probs, targets[..., None], axis=-1).mean(), np.exp(log_probs)


def gpt_forward(params, config, tokens, targets=None):
    B, T = tokens.shape
    n_heads, use_mlp, use_residual = config["n_heads"], config.get("mlp", True), config.get("residual", True)
    x = params["wte"][tokens] + params["wpe"][:T]
    layers = []
    for l in range(config["n_layers"]):
        layer = {}
        attn_in, layer["ln1"] = layer_norm_forward(x, params[f"{l}.ln1_g"], params[f"{l}.ln1_b"])
        attn_out, layer["attention"] = attention_forward(attn_in, params[f"{l}.W_Q"], params[f"{l}.W_K"],
                                                         params[f"{l}.W_V"], params[f"{l}.W_O"], n_heads)
        x = x + attn_out if use_residual else attn_out
        if use_mlp:
            mlp_in, layer["ln2"] = layer_norm_forward(x, params[f"{l}.ln2_g"], params[f"{l}.ln2_b"])
            hidden, layer["gelu"] = gelu_forward(mlp_in @ params[f"{l}.W1"] + params[f"{l}.b1"])
            mlp_out = hidden @ params[f"{l}.W2"] + params[f"{l}.b2"]
            x = x + mlp_out if use_residual else mlp_out
            layer["mlp_in"], layer["hidden"] = mlp_in, hidden
        layers.append(layer)
    x_final, ln_final_cache = layer_norm_forward(x, params["lnf_g"], params["lnf_b"])
    logits = x_final @ params["W_head"] + params["b_head"]
    if targets is None:
        return logits, None, None
    loss, probs = cross_entropy(logits, targets)
    return logits, loss, {"tokens": tokens, "targets": targets, "layers": layers, "x_final": x_final,
                          "ln_final": ln_final_cache, "probs": probs}


def gpt_backward(params, config, cache):
    tokens, targets = cache["tokens"], cache["targets"]
    B, T = tokens.shape
    V, d, n_heads = config["vocab_size"], config["d_model"], config["n_heads"]
    use_mlp, use_residual = config.get("mlp", True), config.get("residual", True)
    N = B * T
    grads = {}
    d_logits = cache["probs"].reshape(N, V).copy()
    d_logits[np.arange(N), targets.reshape(-1)] -= 1.0
    d_logits /= N
    grads["W_head"] = cache["x_final"].reshape(N, d).T @ d_logits
    grads["b_head"] = d_logits.sum(axis=0)
    dx, grads["lnf_g"], grads["lnf_b"] = layer_norm_backward((d_logits @ params["W_head"].T).reshape(B, T, d),
                                                             cache["ln_final"])
    for l in reversed(range(config["n_layers"])):
        layer = cache["layers"][l]
        if use_mlp:
            d_mlp_out = dx.reshape(N, d)
            grads[f"{l}.W2"] = layer["hidden"].reshape(N, -1).T @ d_mlp_out
            grads[f"{l}.b2"] = d_mlp_out.sum(axis=0)
            d_pre = gelu_backward((d_mlp_out @ params[f"{l}.W2"].T).reshape(B, T, -1), layer["gelu"]).reshape(N, -1)
            grads[f"{l}.W1"] = layer["mlp_in"].reshape(N, d).T @ d_pre
            grads[f"{l}.b1"] = d_pre.sum(axis=0)
            d_branch, grads[f"{l}.ln2_g"], grads[f"{l}.ln2_b"] = layer_norm_backward(
                (d_pre @ params[f"{l}.W1"].T).reshape(B, T, d), layer["ln2"])
            dx = dx + d_branch if use_residual else d_branch
        d_attn_in, grads[f"{l}.W_Q"], grads[f"{l}.W_K"], grads[f"{l}.W_V"], grads[f"{l}.W_O"] = attention_backward(
            dx, layer["attention"], params[f"{l}.W_Q"], params[f"{l}.W_K"], params[f"{l}.W_V"], params[f"{l}.W_O"], n_heads)
        d_branch, grads[f"{l}.ln1_g"], grads[f"{l}.ln1_b"] = layer_norm_backward(d_attn_in, layer["ln1"])
        dx = dx + d_branch if use_residual else d_branch
    one_hot = np.zeros((N, V), dtype=dx.dtype)
    one_hot[np.arange(N), tokens.reshape(-1)] = 1.0
    grads["wte"] = one_hot.T @ dx.reshape(N, d)
    grads["wpe"] = np.zeros_like(params["wpe"])
    grads["wpe"][:T] = dx.sum(axis=0)
    return grads


def lr_at(step, total_steps, peak_lr, warmup_steps, min_ratio=0.1):
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    min_lr = min_ratio * peak_lr
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def get_batch(source, batch_size, block_size, generator):
    starts = generator.integers(0, len(source) - block_size - 1, size=batch_size)
    return (np.stack([source[s:s + block_size] for s in starts]),
            np.stack([source[s + 1:s + block_size + 1] for s in starts]))


def parameter_formula(V, T, d, L):
    return V * d + T * d + L * (12 * d * d + 9 * d) + 2 * d + d * V + V


def gpt2_parameters(V, T, d, L):
    return V * d + T * d + L * (12 * d * d + 13 * d) + 2 * d


# ================================================================ compute
def compute():
    text = dataset_path(GPT_FOLDER, "tinyshakespeare.txt").read_text(encoding="utf-8")
    chars = sorted(set(text))
    V = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = np.array([stoi[ch] for ch in text], dtype=np.int64)
    split_at = int(0.9 * len(data))
    train_data, val_data = data[:split_at], data[split_at:]
    T = 32
    eval_rng = np.random.default_rng(1234)
    eval_batches = [get_batch(val_data, 64, T, eval_rng) for _ in range(20)]

    bigram_counts = np.ones((V, V))
    np.add.at(bigram_counts, (train_data[:-1], train_data[1:]), 1)
    bigram_probs = bigram_counts / bigram_counts.sum(axis=1, keepdims=True)
    bigram_loss = float(np.mean([-np.log(bigram_probs[x, y]).mean() for x, y in eval_batches]))
    bigram_by_position = np.mean([-np.log(bigram_probs[x, y]).mean(axis=0) for x, y in eval_batches], axis=0)

    def evaluate(params, config):
        return float(np.mean([gpt_forward(params, config, x, y)[1] for x, y in eval_batches]))

    def train(config, steps, batch_size, eval_every, peak_lr=3e-3, seed=0):
        params = {name: p.astype(np.float32) for name, p in init_gpt(config, seed).items()}
        m = {name: np.zeros_like(p) for name, p in params.items()}
        v = {name: np.zeros_like(p) for name, p in params.items()}
        data_rng = np.random.default_rng(seed)
        warmup = max(1, steps // 20)
        initial = evaluate(params, config)
        history = {"step": [0], "train": [initial], "val": [initial]}
        recent = []
        for step in range(steps):
            x, y = get_batch(train_data, batch_size, config["block_size"], data_rng)
            _, loss, cache = gpt_forward(params, config, x, y)
            grads = gpt_backward(params, config, cache)
            norm = math.sqrt(sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads.values()))
            scale = min(1.0, 1.0 / (norm + 1e-12))
            grads = {name: g * scale for name, g in grads.items()}
            lr = lr_at(step, steps, peak_lr, warmup)
            t = step + 1
            for name, g in grads.items():
                m[name] *= 0.9
                m[name] += 0.1 * g
                v[name] *= 0.99
                v[name] += 0.01 * g * g
                m_hat = m[name] / (1 - 0.9 ** t)
                v_hat = v[name] / (1 - 0.99 ** t)
                if params[name].ndim == 2:
                    params[name] -= lr * 0.1 * params[name]
                params[name] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            recent.append(float(loss))
            if (step + 1) % eval_every == 0 or step + 1 == steps:
                history["step"].append(step + 1)
                history["train"].append(float(np.mean(recent)))
                history["val"].append(evaluate(params, config))
                recent = []
        return params, history

    config = dict(vocab_size=V, d_model=64, n_heads=4, n_layers=2, block_size=T)
    params, history = train(config, 3000, 64, 250)
    print("trained the main model")

    by_position = np.zeros(T)
    for x, y in eval_batches:
        log_probs = log_softmax(gpt_forward(params, config, x)[0])
        by_position += -np.take_along_axis(log_probs, y[..., None], axis=-1)[..., 0].mean(axis=0)
    by_position /= len(eval_batches)

    ablations = {"full": {}, "no_mlp": {"mlp": False}, "no_res": {"residual": False},
                 "1block": {"n_layers": 1}, "05": {"n_layers": 1, "mlp": False}}
    ablation_losses = {}
    for key, change in ablations.items():
        _, h = train({**config, **change}, 1000, 32, 100)
        ablation_losses[key] = h["val"][-1]
        print("trained ablation", key)
    main_budget = {"full": history["val"][-1]}
    for key in ("no_mlp", "1block"):
        _, h = train({**config, **ablations[key]}, 3000, 64, 3000)
        main_budget[key] = h["val"][-1]
        print("trained", key, "at the main budget")
    unigram_probs = np.bincount(train_data, minlength=V) / len(train_data)
    unigram_loss = float(np.mean([-np.log(unigram_probs[y]).mean() for _, y in eval_batches]))

    # gradient check of the whole tiny model (float64, every entry)
    tiny = dict(vocab_size=V, d_model=8, n_heads=2, n_layers=2, block_size=6)
    r = np.random.default_rng(0)
    p_tiny = init_gpt(tiny, seed=0)
    for name in p_tiny:
        p_tiny[name] = p_tiny[name] + r.normal(0, 0.3, p_tiny[name].shape)
    x, y = get_batch(train_data, 3, 5, r)
    _, _, cache = gpt_forward(p_tiny, tiny, x, y)
    grads = gpt_backward(p_tiny, tiny, cache)
    worst, n_checked = 0.0, 0
    for name, array in p_tiny.items():
        numeric = np.zeros_like(array)
        for index in np.ndindex(array.shape):
            old = array[index]
            array[index] = old + 1e-5
            f_plus = gpt_forward(p_tiny, tiny, x, y)[1]
            array[index] = old - 1e-5
            f_minus = gpt_forward(p_tiny, tiny, x, y)[1]
            array[index] = old
            numeric[index] = (f_plus - f_minus) / 2e-5
        err = np.linalg.norm(grads[name] - numeric) / (np.linalg.norm(grads[name]) + np.linalg.norm(numeric))
        worst = max(worst, err)
        n_checked += array.size

    return dict(history=history, gpt=history["val"][-1], bigram=bigram_loss, uniform=math.log(V),
                by_position=by_position, bigram_by_position=bigram_by_position, ablations=ablation_losses,
                main_budget=main_budget, unigram=unigram_loss,
                grad_worst=worst, grad_n=n_checked, n_params=sum(p.size for p in params.values()))


def cached(compute_fn):
    cache_dir = os.environ.get("CONCEPT_CACHE")
    if not cache_dir:
        return compute_fn()
    path = Path(cache_dir) / "gpt_06.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    result = compute_fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(result))
    return result


def close(name, value):
    expected = NOTEBOOK.get(name)
    if expected is None:
        return
    assert abs(value - expected) <= TOLERANCE, f"{name}: computed {value:.4f}, notebook {expected:.4f}"


# ================================================================ sheet
def sheet():
    r = cached(compute)
    A, M = r["ablations"], r["main_budget"]
    for name, value in [("uniform", r["uniform"]), ("bigram", r["bigram"]), ("gpt", r["gpt"]),
                        ("abl_full", A["full"]), ("abl_no_mlp", A["no_mlp"]), ("abl_no_res", A["no_res"]),
                        ("abl_1block", A["1block"]), ("abl_05", A["05"]), ("unigram", r["unigram"]),
                        ("main_no_mlp", M["no_mlp"]), ("main_1block", M["1block"])]:
        close(name, value)
    # closed-form checks
    assert parameter_formula(65, 32, 64, 2) == 110017 == r["n_params"]
    assert gpt2_parameters(50257, 1024, 768, 12) == 124439808
    gpt3 = gpt2_parameters(50257, 2048, 12288, 96)
    assert abs(gpt3 / 1e9 - 174.6) < 0.05
    assert r["grad_n"] == 2849 and r["grad_worst"] < 1e-7

    fig = new_figure("The whole machine: a GPT in numpy",
                     "Embeddings, two transformer blocks, a softmax — forward and backward by hand, "
                     f"gradient-checked, trained to {r['gpt']:.2f} nats per character")
    gs = grid(fig, wspace=0.36)

    # [0,0] the block
    panel(fig.add_subplot(gs[0, 0]), "One block, stacked L times", [
        r"$H = X + \mathrm{Attention}(\mathrm{LN}_1(X))$   (notebook 05)",
        r"$Y = H + \mathrm{MLP}(\mathrm{LN}_2(H))$   (notebook 03)",
        r"$\mathrm{MLP}(z) = \mathrm{GELU}(zW_1 + b_1)\,W_2 + b_2$,  width $4d$",
        "",
        r"bottom: $X_0 = E[\mathrm{tokens}] + P[0{:}T]$   (notebooks 04, 05)",
        r"top: logits $= \mathrm{LN}_f(X_L)\,W_{\mathrm{head}} + b$, cross-entropy",
        "",
        r"backward: a residual copies the gradient;",
        r"LN removes its mean and its $\hat{x}$-part;",
        r"attention: $dS = P \odot (dP - \mathrm{rowsum}(dP \odot P))$",
    ], fontsize=10.8, spacing=0.083)

    # [0,1] training curve
    ax = fig.add_subplot(gs[0, 1])
    h = r["history"]
    ax.plot(h["step"], h["train"], "o-", color=BLUE_LIGHT, linewidth=2, markersize=4, label="training (interval mean)")
    ax.plot(h["step"], h["val"], "s-", color=BLUE, linewidth=2, markersize=4, label="validation")
    ax.axhline(r["uniform"], color=MUTED, linestyle=":", linewidth=1.5)
    ax.axhline(r["bigram"], color=ORANGE, linestyle="--", linewidth=1.5)
    ax.text(3000, r["uniform"] - 0.08, f"uniform {r['uniform']:.2f}", ha="right", va="top", fontsize=9.5, color=MUTED)
    ax.text(3000, r["bigram"] + 0.06, f"bigram {r['bigram']:.2f}", ha="right", va="bottom", fontsize=9.5, color=ORANGE)
    ax.set_ylim(1.0, 4.4)
    ax.set_xlabel("step (64 windows of 32 characters)")
    ax.set_ylabel("loss (nats per character)")
    ax.set_title("AdamW, warmup + cosine, 3,000 steps")
    ax.grid(True)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), fontsize=9.5)

    # [0,2] scoreboard
    ax = fig.add_subplot(gs[0, 2])
    rows = [("uniform", r["uniform"], MUTED), ("char. frequencies", r["unigram"], MUTED),
            ("bigram", r["bigram"], ORANGE),
            ("no residuals (s)", A["no_res"], BLUE_LIGHT), ("1 block, no MLP (s)", A["05"], BLUE_LIGHT),
            ("full (s)", A["full"], BLUE_LIGHT),
            ("no MLP (m)", M["no_mlp"], BLUE), ("1 block (m)", M["1block"], BLUE),
            ("full (m)", M["full"], AQUA)]
    positions = np.arange(len(rows))[::-1]
    ax.barh(positions, [v for _, v, _ in rows], color=[c for _, _, c in rows], height=0.7, zorder=2)
    for y, (_, value, _) in zip(positions, rows):
        ax.text(value + 0.05, y, f"{value:.2f}", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(positions, [name for name, _, _ in rows], fontsize=9)
    ax.set_xlim(0, 4.9)
    ax.set_xlabel("loss (nats); s: 1,000 steps × 32, m: 3,000 × 64")
    ax.set_title("Scoreboard and ablations")
    ax.grid(axis="x", zorder=0)
    ax.tick_params(axis="y", length=0)

    # [1,0] loss by position
    ax = fig.add_subplot(gs[1, 0])
    positions = np.arange(1, 33)
    ax.plot(positions, r["by_position"], "o-", color=BLUE, linewidth=2, markersize=4, label="GPT")
    ax.plot(positions, r["bigram_by_position"], "s--", color=ORANGE, linewidth=1.5, markersize=3.5, label="bigram")
    ax.set_ylim(1.0, 3.2)
    ax.set_xlabel("characters of context (position + 1)")
    ax.set_ylabel("loss (nats per character)")
    ax.set_title("Context pays: loss by position")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9.5)

    # [1,1] KV cache cost
    ax = fig.add_subplot(gs[1, 1])
    d = 64
    t = np.arange(1, 257)
    full = 12 * t * d * d + 2 * t * t * d
    cache = 12 * d * d + 2 * t * d
    ax.loglog(t, full, color=MUTED, linewidth=2.5, base=2, label=r"recompute: $12td^2 + 2t^2d$")
    ax.loglog(t, cache, color=AQUA, linewidth=2.5, base=2, label=r"KV cache: $12d^2 + 2td$")
    ratio32 = sum(12 * k * d * d + 2 * k * k * d for k in range(1, 33)) / sum(12 * d * d + 2 * k * d for k in range(1, 33))
    assert abs(ratio32 - 16.71) < 0.01
    ax.set_xlabel("context length t (tokens)")
    ax.set_ylabel("multiply-adds per new token, per block")
    ax.set_title(f"KV cache: same logits, {ratio32:.1f}x less work for 32 tokens")
    ax.grid(True, which="major")
    ax.legend(loc="upper left", fontsize=9.5)

    # [1,2] numbers
    panel(fig.add_subplot(gs[1, 2]), "Checked, counted, scaled", [
        f"gradient check: {r['grad_n']:,} partial derivatives,",
        f"worst relative error {r['grad_worst']:.0e}",
        "",
        r"$N = Vd + Td + L(12d^2 + 9d) + 2d + dV + V$",
        f"this model: {r['n_params']:,} (formula = code)",
        f"GPT-2 small: {gpt2_parameters(50257, 1024, 768, 12):,}",
        "   (12 blocks, d 768, 12 heads, context 1,024)",
        f"GPT-3: {gpt3 / 1e9:.1f} billion",
        "   (96 blocks, d 12,288, 96 heads, context 2,048)",
        "same block — different scale, tokens, data",
    ], fontsize=11, spacing=0.08)

    _save(fig, folder=GPT_FOLDER / "img", name="06_the_whole_machine.png")


if __name__ == "__main__":
    sheet()
