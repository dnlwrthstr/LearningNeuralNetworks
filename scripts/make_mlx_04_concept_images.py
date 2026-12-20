#!/usr/bin/env python3
"""Concept sheet for 03_mlx/04_ensembling_language_models.ipynb.

Recomputes every number on the sheet from the notebook's data, seeds and hyperparameters (three
small GPTs trained in MLX for 1,500 steps each, scored on the validation stream with sliding
windows), runs the notebook's numpy cross-checks, and checks the trained quantities against the
values the notebook prints within a tolerance (Metal training is not bit-for-bit reproducible).
Those values are the NOTEBOOK constants below, copied into this script because committed
notebooks carry no outputs: update them when the notebook's printed numbers change.

Writes 03_mlx/img/04_ensembling.png. Needs mlx (Apple silicon). Training takes under a minute. Set
CONCEPT_CACHE=<dir> to cache the computed results between runs while iterating on the layout.

Run from anywhere:  python scripts/make_mlx_04_concept_images.py
"""
import math
import os
import pickle
from functools import partial
from pathlib import Path

import numpy as np

from viz_style import (REPO, INK, MUTED, BLUE, BLUE_LIGHT, ORANGE, AQUA, dataset_path, new_figure, grid, panel)
from viz_style import save as _save

MLX = REPO / "03_mlx"

# Test losses printed by PyTorch notebook 04 (shown next to the MLX numbers).
PYTORCH_04 = {"A": 1.7971, "B": 1.7805, "C": 1.9141, "mix": 1.7245, "poe": 1.7226}
# Values printed by the MLX notebook (Apple-silicon GPU run); None skips the check.
NOTEBOOK = {"A": 1.6767, "B": 1.6822, "C": 1.8094, "mix": 1.6155, "poe": 1.6184, "mix_em": 1.6039}
TOLERANCE = 0.03


def close(name, value):
    expected = NOTEBOOK.get(name)
    if expected is None:
        return
    assert abs(value - expected) <= TOLERANCE, f"{name}: computed {value:.4f}, notebook {expected:.4f}"


# ================================================================ compute
def compute():
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    text = dataset_path(MLX, "tinyshakespeare.txt").read_text(encoding="utf-8")
    chars = sorted(set(text))
    V = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    data = np.array([stoi[c] for c in text], dtype=np.int32)
    split_at = int(0.9 * len(data))
    train_data, val_data = data[:split_at], data[split_at:]
    state = {"rng": np.random.default_rng(42)}

    def get_batch(batch_size, block_size):
        starts = state["rng"].integers(0, len(train_data) - block_size - 1, size=batch_size)
        x = np.stack([train_data[s:s + block_size] for s in starts])
        y = np.stack([train_data[s + 1:s + block_size + 1] for s in starts])
        return mx.array(x), mx.array(y)

    class Attention(nn.Module):
        def __init__(self, d, h, T):
            super().__init__()
            self.n_heads, self.d_head = h, d // h
            self.W_Q, self.W_K = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
            self.W_V, self.W_O = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
            self._mask = mx.tril(mx.ones((T, T), dtype=mx.bool_))

        def __call__(self, x):
            B, T, d = x.shape
            split = lambda t: t.reshape(B, T, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
            q, k, v = split(self.W_Q(x)), split(self.W_K(x)), split(self.W_V(x))
            s = mx.where(self._mask[:T, :T], q @ k.transpose(0, 1, 3, 2) / math.sqrt(self.d_head), -mx.inf)
            return self.W_O((mx.softmax(s, axis=-1) @ v).transpose(0, 2, 1, 3).reshape(B, T, d))

    class MLP(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

        def __call__(self, x):
            return self.fc2(nn.gelu(self.fc1(x)))

    class Block(nn.Module):
        def __init__(self, d, h, T):
            super().__init__()
            self.ln1, self.attention, self.ln2, self.mlp = nn.LayerNorm(d), Attention(d, h, T), nn.LayerNorm(d), MLP(d)

        def __call__(self, x):
            x = x + self.attention(self.ln1(x))
            return x + self.mlp(self.ln2(x))

    class GPT(nn.Module):
        def __init__(self, d_model, n_heads, n_layers, block_size):
            super().__init__()
            self.block_size = block_size
            self.token_embedding = nn.Embedding(V, d_model)
            self.position_embedding = nn.Embedding(block_size, d_model)
            self.blocks = [Block(d_model, n_heads, block_size) for _ in range(n_layers)]
            self.ln_final, self.head = nn.LayerNorm(d_model), nn.Linear(d_model, V)

        def __call__(self, tokens):
            x = self.token_embedding(tokens) + self.position_embedding(mx.arange(tokens.shape[1]))
            for block in self.blocks:
                x = block(x)
            return self.head(self.ln_final(x))

    def train(model, steps):
        optimizer = optim.AdamW(learning_rate=1e-3, weight_decay=0.01)
        loss_fn = lambda m, x, y: nn.losses.cross_entropy(m(x).reshape(-1, V), y.reshape(-1), reduction="mean")
        loss_and_grad = nn.value_and_grad(model, loss_fn)
        st = [model.state, optimizer.state]

        @partial(mx.compile, inputs=st, outputs=st)
        def step(x, y):
            loss, grads = loss_and_grad(model, x, y)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            optimizer.update(model, grads)
            return loss

        model.train()
        for _ in range(steps):
            step(*get_batch(64, model.block_size))
            mx.eval(st)
        model.eval()
        return model

    def logits_on_stream(model, stream):
        T, half, n = model.block_size, model.block_size // 2, len(stream) - 1
        out, filled = np.empty((n, V), dtype=np.float32), np.zeros(n, dtype=bool)
        starts = list(range(0, n - T + 1, half))
        if starts[-1] != n - T:
            starts.append(n - T)
        for i in range(0, len(starts), 64):
            chunk = starts[i:i + 64]
            logits = np.array(model(mx.array(np.stack([stream[s:s + T] for s in chunk]))))
            for row, s in enumerate(chunk):
                keep = 0 if s == 0 else half
                pos = np.arange(s + keep, s + T)
                new = ~filled[pos]
                out[pos[new]] = logits[row, keep:][new]
                filled[pos[new]] = True
        return mx.array(out)

    members = {"A": (dict(d_model=96, n_heads=4, n_layers=3, block_size=64), 0),
               "B": (dict(d_model=96, n_heads=4, n_layers=3, block_size=64), 1),
               "C": (dict(d_model=64, n_heads=4, n_layers=2, block_size=32), 2)}
    log_probs = {}
    for name, (config, seed) in members.items():
        mx.random.seed(seed)
        state["rng"] = np.random.default_rng(seed)
        model = GPT(**config)
        mx.eval(model.parameters())
        train(model, 1500)
        log_probs[name] = nn.log_softmax(logits_on_stream(model, val_data), axis=-1)
        print("trained member", name)

    targets = mx.array(val_data[1:])
    n = targets.shape[0]
    tune, test = mx.arange(0, n // 2), mx.arange(n // 2, n)

    def nll(lp, rows=test):
        return -lp[rows, targets[rows]].mean().item()

    def mixture(lps, w):
        return mx.logsumexp(mx.stack(lps) + mx.log(mx.array(w, dtype=mx.float32))[:, None, None], axis=0)

    def poe(lps, w):
        return nn.log_softmax((mx.array(w, dtype=mx.float32)[:, None, None] * mx.stack(lps)).sum(axis=0), axis=-1)

    names = ["A", "B", "C"]
    lps = [log_probs[k] for k in names]
    equal = [1 / 3] * 3
    mix_eq, poe_eq = mixture(lps, equal), poe(lps, equal)

    # numpy float64 cross-check on the test half
    test_np = np.array(test)
    st_np = np.stack([np.array(lp, dtype=np.float64)[test_np] for lp in lps])
    mix_np = np.log(np.exp(st_np).mean(axis=0))
    poe_raw = st_np.mean(axis=0)
    poe_np = poe_raw - np.log(np.exp(poe_raw).sum(axis=1, keepdims=True))
    diff_mix = float(np.abs(np.array(mix_eq)[test_np] - mix_np).max())
    diff_poe = float(np.abs(np.array(poe_eq)[test_np] - poe_np).max())

    # EM
    P = np.stack([np.exp(np.array(lp[tune, targets[tune]], dtype=np.float64)) for lp in lps])
    w = np.full(3, 1 / 3)
    for _ in range(30):
        weighted = w[:, None] * P
        w = (weighted / weighted.sum(0, keepdims=True)).mean(1)
    em_weights = w

    # free PoE weights with mx.value_and_grad + apply_gradients
    lp_tune = mx.stack([lp[tune] for lp in lps])
    y_tune, idx = targets[tune], mx.arange(tune.shape[0])
    loss_fn = lambda p: -nn.log_softmax((p["a"][:, None, None] * lp_tune).sum(0), axis=-1)[idx, y_tune].mean()
    params = {"a": mx.full((3,), 1 / 3)}
    opt = optim.Adam(learning_rate=0.02, bias_correction=True)
    loss_and_grad = mx.value_and_grad(loss_fn)
    for _ in range(300):
        _, grads = loss_and_grad(params)
        params = opt.apply_gradients(grads, params)
        mx.eval(params, opt.state)
    poe_weights = np.array(params["a"])

    permutation = mx.array(np.random.default_rng(0).permutation(V))
    scrambled = [log_probs["A"], log_probs["B"], log_probs["C"][:, permutation]]

    start = int(test[0].item()) + 2000
    trace_rows = mx.arange(start, start + 40)
    trace = {k: np.exp(np.array(log_probs[k][trace_rows, targets[trace_rows]])) for k in names}
    trace["PoE"] = np.exp(np.array(poe_eq[trace_rows, targets[trace_rows]]))
    trace_chars = [itos[int(t)] for t in np.array(targets[trace_rows])]

    lA, lB = log_probs["A"][test], log_probs["B"][test]
    lavg = mx.logsumexp(mx.stack([lA, lB]) + math.log(0.5), axis=0)
    js = np.array(0.5 * (mx.exp(lA) * (lA - lavg)).sum(-1) + 0.5 * (mx.exp(lB) * (lB - lavg)).sum(-1))
    ti, yt = mx.arange(test.shape[0]), targets[test]
    avg_loss = 0.5 * (-lA[ti, yt] - lB[ti, yt])
    poe_ab = poe([log_probs["A"], log_probs["B"]], [0.5, 0.5])[test]
    gain_poe = np.array(avg_loss + poe_ab[ti, yt])
    gain_mix = np.array(avg_loss + lavg[ti, yt])
    bins = np.array_split(np.argsort(js), 10)

    return dict(
        losses={"A": nll(lps[0]), "B": nll(lps[1]), "C": nll(lps[2]), "mix": nll(mix_eq), "poe": nll(poe_eq),
                "mix_em": nll(mixture(lps, em_weights)), "poe_fit": nll(poe(lps, poe_weights)),
                "poe_scrambled": nll(poe(scrambled, equal))},
        diff_mix=diff_mix, diff_poe=diff_poe, em_weights=em_weights, poe_weights=poe_weights,
        trace=trace, trace_chars=trace_chars,
        bin_js=[js[b].mean() for b in bins], bin_gain_poe=[gain_poe[b].mean() for b in bins],
        bin_gain_mix=[gain_mix[b].mean() for b in bins],
    )


def cached(compute_fn):
    cache_dir = os.environ.get("CONCEPT_CACHE")
    if not cache_dir:
        return compute_fn()
    path = Path(cache_dir) / "mlx_04.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    result = compute_fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(result))
    return result


# ================================================================ sheet
def sheet():
    r = cached(compute)
    L = r["losses"]
    for key in NOTEBOOK:
        close(key, L[key])
    assert r["diff_mix"] < 1e-4 and r["diff_poe"] < 1e-4, (r["diff_mix"], r["diff_poe"])

    best = min(L["A"], L["B"], L["C"])
    fig = new_figure("Ensembling language models (MLX)",
                     "The ensembles of PyTorch notebook 04 in MLX: three independently trained GPTs, "
                     f"perplexity {math.exp(best):.2f} → {math.exp(L['poe']):.2f}")
    gs = grid(fig)

    panel(fig.add_subplot(gs[0, 0]), "PyTorch → MLX", [
        "`F.log_softmax → nn.log_softmax`",
        "`torch.logsumexp → mx.logsumexp`",
        "",
        "`.backward(); a.grad → mx.grad(f)(a)`",
        "`optimizer.step() → apply_gradients`",
        "`optim.Adam(..., bias_correction=True)`",
        "",
        "`multinomial(softmax) → categorical`",
        "eager, member by member → one lazy graph",
    ], fontsize=11.5, spacing=0.083)

    ax = fig.add_subplot(gs[0, 1])
    keys, labels = ["A", "B", "C", "mix", "poe"], ["A", "B", "C", "mixture", "PoE"]
    x = np.arange(len(keys))
    torch_ppl = [math.exp(PYTORCH_04[k]) for k in keys]
    mlx_ppl = [math.exp(L[k]) for k in keys]
    ax.bar(x - 0.2, torch_ppl, width=0.38, color=MUTED, label="PyTorch 04", zorder=2)
    ax.bar(x + 0.2, mlx_ppl, width=0.38, color=AQUA, label="MLX 04", zorder=2)
    for xi, v in zip(x + 0.2, mlx_ppl):
        ax.text(xi, v + 0.04, f"{v:.2f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, labels)
    ax.set_ylim(4.5, max(mlx_ppl + torch_ppl) + 0.6)
    ax.set_ylabel("test perplexity (axis from 4.5)")
    ax.set_title("Two frameworks, independent runs, one pattern")
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper left", fontsize=9.5)

    em, fit = r["em_weights"], r["poe_weights"]
    panel(fig.add_subplot(gs[0, 2]), "Checked against numpy (float64)", [
        f"mixture: max |MLX − numpy| = {r['diff_mix']:.1e}",
        f"product of experts: max |MLX − numpy| = {r['diff_poe']:.1e}",
        r"$\partial\mathcal{L}/\partial a_k = w_k - \bar r_k$  =  mx.grad",
        "",
        f"EM weights A, B, C: {em[0]:.2f}, {em[1]:.2f}, {em[2]:.2f}",
        f"free PoE weights: {fit[0]:.2f}, {fit[1]:.2f}, {fit[2]:.2f}",
        f"EM mixture: {L['mix_em']:.3f}   fitted PoE: {L['poe_fit']:.3f}",
        "",
        f"C scrambled: PoE {L['poe_scrambled']:.3f}, no error raised",
    ], fontsize=11, spacing=0.083)

    ax = fig.add_subplot(gs[1, 0])
    xs = np.arange(len(r["trace_chars"]))
    for key, color in [("A", BLUE_LIGHT), ("B", MUTED), ("C", ORANGE)]:
        ax.plot(xs, r["trace"][key], ":", color=color, linewidth=1.3, label=f"member {key}")
    ax.plot(xs, r["trace"]["PoE"], "-o", color=AQUA, markersize=3, linewidth=2, label="PoE")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 3)
    ax.set_xticks(xs, ["␣" if c == " " else ("↵" if c == "\n" else c) for c in r["trace_chars"]], fontsize=8)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("p(actual next character)")
    ax.set_title("What each model gave the true next character")
    ax.grid(axis="y")
    ax.legend(loc="lower left", fontsize=8.5, ncol=4)

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(r["bin_js"], r["bin_gain_mix"], "s--", color=BLUE, linewidth=2, label="mixture A+B")
    ax.plot(r["bin_js"], r["bin_gain_poe"], "o-", color=AQUA, linewidth=2, label="product of experts A+B")
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("disagreement of A and B (JS divergence, nats)")
    ax.set_ylabel("average member loss − ensemble loss")
    ax.set_title("The gain lives where the members disagree")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=9.5)

    panel(fig.add_subplot(gs[1, 2]), "What carries over from PyTorch", [
        f"best member {best:.3f} → PoE {L['poe']:.3f} nats per character",
        f"PyTorch 04: {min(PYTORCH_04['A'], PYTORCH_04['B'], PYTORCH_04['C']):.3f} → {PYTORCH_04['poe']:.3f}",
        r"never worse than the average member",
        r"(Jensen for the mixture, AM–GM for PoE)",
        "",
        "raw logits = product of experts; the mixture",
        "needs normalized log-probabilities",
        "temperature commutes with PoE, not the mixture",
        "",
        "the weak member C earns little or no weight",
    ], fontsize=11, spacing=0.083)

    _save(fig, folder=MLX / "img", name="04_ensembling.png")


if __name__ == "__main__":
    sheet()
