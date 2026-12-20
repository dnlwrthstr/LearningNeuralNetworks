#!/usr/bin/env python3
"""Concept sheet for 02_pytorch/04_ensembling_language_models.ipynb.

Recomputes every number on the sheet from the notebook's data, seeds and hyperparameters (three
small GPTs trained for 1,500 steps each, scored on the validation stream with sliding windows) and
checks them against the values the notebook prints. Training on a GPU is not bit-for-bit
reproducible across devices and library versions, so trained quantities are checked within a
tolerance; Example 1 is checked exactly. The values are the NOTEBOOK constants below, copied
into this script because committed notebooks carry no outputs: update them when the
notebook's printed numbers change.

Writes 02_pytorch/img/04_ensembling.png. Needs torch. Training takes about two minutes on an
Apple-silicon GPU. Set CONCEPT_CACHE=<dir> to cache the computed results between runs while
iterating on the layout (the cache never goes into the repo).

Run from anywhere:  python scripts/make_pytorch_04_concept_images.py
"""
import math
import os
import pickle
from pathlib import Path

import numpy as np

from viz_style import (REPO, INK, MUTED, BLUE, BLUE_LIGHT, ORANGE, AQUA, dataset_path, new_figure, grid, panel)
from viz_style import save as _save

PYTORCH = REPO / "02_pytorch"

# Values printed by the notebook (Apple-silicon GPU run); trained quantities are compared with a tolerance.
NOTEBOOK = {
    "loss_A": 1.7971, "loss_B": 1.7805, "loss_C": 1.9141,
    "loss_mix": 1.7245, "loss_poe": 1.7226, "loss_mix_em": 1.7140, "loss_poe_fit": 1.7229,
    "loss_mix_scrambled": 2.065, "loss_poe_scrambled": 2.257, "loss_A_3000": 1.6799,
}
TOLERANCE = 0.03


def close(name, value):
    expected = NOTEBOOK.get(name)
    if expected is None:
        return
    assert abs(value - expected) <= TOLERANCE, f"{name}: computed {value:.4f}, notebook {expected:.4f}"


# ================================================================ compute
def compute():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    text = dataset_path(PYTORCH, "tinyshakespeare.txt").read_text(encoding="utf-8")
    chars = sorted(set(text))
    V = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.int64)
    split_at = int(0.9 * len(data))
    train_data, val_data = data[:split_at], data[split_at:]

    def get_batch(batch_size, block_size):
        starts = torch.randint(0, len(train_data) - block_size - 1, (batch_size,))
        x = torch.stack([train_data[s:s + block_size] for s in starts])
        y = torch.stack([train_data[s + 1:s + block_size + 1] for s in starts])
        return x.to(device), y.to(device)

    class Attention(nn.Module):
        def __init__(self, d, h, T):
            super().__init__()
            self.h, self.dh = h, d // h
            self.W_Q, self.W_K = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
            self.W_V, self.W_O = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
            self.register_buffer("causal_mask", torch.tril(torch.ones(T, T, dtype=torch.bool)))

        def forward(self, x):
            B, T, d = x.shape
            q = self.W_Q(x).view(B, T, self.h, self.dh).transpose(1, 2)
            k = self.W_K(x).view(B, T, self.h, self.dh).transpose(1, 2)
            v = self.W_V(x).view(B, T, self.h, self.dh).transpose(1, 2)
            s = (q @ k.transpose(-2, -1) / math.sqrt(self.dh)).masked_fill(~self.causal_mask[:T, :T], float("-inf"))
            return self.W_O((F.softmax(s, dim=-1) @ v).transpose(1, 2).reshape(B, T, d))

    class Block(nn.Module):
        def __init__(self, d, h, T):
            super().__init__()
            self.ln1, self.attention, self.ln2 = nn.LayerNorm(d), Attention(d, h, T), nn.LayerNorm(d)
            self.mlp = nn.Module()
            self.mlp.net = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

        def forward(self, x):
            x = x + self.attention(self.ln1(x))
            return x + self.mlp.net(self.ln2(x))

    class GPT(nn.Module):
        def __init__(self, d_model, n_heads, n_layers, block_size):
            super().__init__()
            self.block_size = block_size
            self.token_embedding = nn.Embedding(V, d_model)
            self.position_embedding = nn.Embedding(block_size, d_model)
            self.blocks = nn.Sequential(*[Block(d_model, n_heads, block_size) for _ in range(n_layers)])
            self.ln_final, self.head = nn.LayerNorm(d_model), nn.Linear(d_model, V)

        def forward(self, tokens):
            T = tokens.shape[1]
            x = self.token_embedding(tokens) + self.position_embedding(torch.arange(T, device=tokens.device))
            return self.head(self.ln_final(self.blocks(x)))

    def train(model, steps):
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
        model.train()
        for _ in range(steps):
            x, y = get_batch(64, model.block_size)
            loss = F.cross_entropy(model(x).view(-1, V), y.view(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        return model

    @torch.no_grad()
    def logits_on_stream(model, stream):
        T, half, n = model.block_size, model.block_size // 2, len(stream) - 1
        out, filled = torch.empty(n, V), torch.zeros(n, dtype=torch.bool)
        starts = list(range(0, n - T + 1, half))
        if starts[-1] != n - T:
            starts.append(n - T)
        for i in range(0, len(starts), 64):
            chunk = starts[i:i + 64]
            logits = model(torch.stack([stream[s:s + T] for s in chunk]).to(device)).float().cpu()
            for row, s in enumerate(chunk):
                keep = 0 if s == 0 else half
                pos = torch.arange(s + keep, s + T)
                new = ~filled[pos]
                out[pos[new]] = logits[row, keep:][new]
                filled[pos[new]] = True
        return out

    members = {"A": (dict(d_model=96, n_heads=4, n_layers=3, block_size=64), 0),
               "B": (dict(d_model=96, n_heads=4, n_layers=3, block_size=64), 1),
               "C": (dict(d_model=64, n_heads=4, n_layers=2, block_size=32), 2)}
    log_probs = {}
    for name, (config, seed) in members.items():
        torch.manual_seed(seed)
        model = train(GPT(**config).to(device), 1500)
        log_probs[name] = F.log_softmax(logits_on_stream(model, val_data), dim=-1)
        print("trained member", name)

    targets = val_data[1:]
    n = len(targets)
    tune, test = torch.arange(0, n // 2), torch.arange(n // 2, n)

    def nll(lp, rows=test):
        return -lp[rows, targets[rows]].mean().item()

    def mixture(lps, w):
        st = torch.stack(lps)
        return torch.logsumexp(st + torch.log(torch.as_tensor(w, dtype=st.dtype)).view(-1, 1, 1), dim=0)

    def poe(lps, w):
        st = torch.stack(lps)
        return F.log_softmax((torch.as_tensor(w, dtype=st.dtype).view(-1, 1, 1) * st).sum(0), dim=-1)

    names = ["A", "B", "C"]
    lps = [log_probs[k] for k in names]
    equal = [1 / 3] * 3
    mix_eq, poe_eq = mixture(lps, equal), poe(lps, equal)

    # EM on the tune half
    P = np.stack([lp[tune, targets[tune]].exp().numpy() for lp in lps]).astype(np.float64)
    w = np.full(3, 1 / 3)
    for _ in range(30):
        weighted = w[:, None] * P
        w = (weighted / weighted.sum(0, keepdims=True)).mean(1)
    em_weights = w

    # free product-of-experts weights with Adam
    lp_tune = torch.stack([lp[tune] for lp in lps])
    a = torch.full((3,), 1 / 3, requires_grad=True)
    opt = torch.optim.Adam([a], lr=0.02)
    for _ in range(300):
        loss = -F.log_softmax((a.view(-1, 1, 1) * lp_tune).sum(0), -1)[torch.arange(len(tune)), targets[tune]].mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    poe_weights = a.detach()

    permutation = torch.randperm(V, generator=torch.Generator().manual_seed(0))
    scrambled = [log_probs["A"], log_probs["B"], log_probs["C"][:, permutation]]

    # A trained for 3,000 steps: the equal-compute comparison of Exercise 6
    torch.manual_seed(0)
    single = train(GPT(**members["A"][0]).to(device), 3000)
    loss_A_3000 = nll(F.log_softmax(logits_on_stream(single, val_data), dim=-1))

    # trace and gain-vs-disagreement
    start = int(test[0]) + 2000
    trace_rows = torch.arange(start, start + 40)
    trace = {k: log_probs[k][trace_rows, targets[trace_rows]].exp().numpy() for k in names}
    trace["PoE"] = poe_eq[trace_rows, targets[trace_rows]].exp().numpy()
    trace_chars = [itos[int(t)] for t in targets[trace_rows]]

    lA, lB = log_probs["A"][test], log_probs["B"][test]
    lavg = torch.logsumexp(torch.stack([lA, lB]) + math.log(0.5), 0)
    js = (0.5 * (lA.exp() * (lA - lavg)).sum(-1) + 0.5 * (lB.exp() * (lB - lavg)).sum(-1)).numpy()
    rows = torch.arange(len(test))
    yt = targets[test]
    avg_loss = 0.5 * (-lA[rows, yt] - lB[rows, yt])
    poe_ab = poe([log_probs["A"], log_probs["B"]], [0.5, 0.5])[test]
    gain_poe = (avg_loss + poe_ab[rows, yt]).numpy()
    gain_mix = (avg_loss + lavg[rows, yt]).numpy()
    bins = np.array_split(np.argsort(js), 10)

    return dict(
        losses={"A": nll(lps[0]), "B": nll(lps[1]), "C": nll(lps[2]), "mix": nll(mix_eq), "poe": nll(poe_eq),
                "mix_em": nll(mixture(lps, em_weights)), "poe_fit": nll(poe(lps, poe_weights)),
                "mix_scrambled": nll(mixture(scrambled, equal)), "poe_scrambled": nll(poe(scrambled, equal)),
                "A_3000": loss_A_3000, "AB_poe": nll(poe([log_probs["A"], log_probs["B"]], [0.5, 0.5]))},
        em_weights=em_weights, poe_weights=poe_weights.numpy(),
        trace=trace, trace_chars=trace_chars,
        bin_js=[js[b].mean() for b in bins], bin_gain_poe=[gain_poe[b].mean() for b in bins],
        bin_gain_mix=[gain_mix[b].mean() for b in bins],
    )


def cached(compute_fn):
    cache_dir = os.environ.get("CONCEPT_CACHE")
    if not cache_dir:
        return compute_fn()
    path = Path(cache_dir) / "pytorch_04.pkl"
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
    for key in ["A", "B", "C", "mix", "poe", "mix_em", "poe_fit", "mix_scrambled", "poe_scrambled", "A_3000"]:
        close("loss_" + key, L[key])

    # Example 1, exact
    p1, p2 = np.array([0.60, 0.39, 0.01]), np.array([0.01, 0.39, 0.60])
    p_mix = 0.5 * (p1 + p2)
    geometric = np.sqrt(p1 * p2)
    p_poe = geometric / geometric.sum()
    assert np.allclose(p_mix, [0.305, 0.39, 0.305]) and np.allclose(np.round(p_poe, 3), [0.142, 0.716, 0.142])

    best = min(L["A"], L["B"], L["C"])
    fig = new_figure("Ensembling language models",
                     "Three small GPTs on one 65-character vocabulary, combined at every position: "
                     f"perplexity {math.exp(best):.2f} → {math.exp(L['poe']):.2f}")
    gs = grid(fig)

    # [0,0] formulas
    panel(fig.add_subplot(gs[0, 0]), "Two ways to combine K models", [
        r"mixture — average the probabilities (hedges)",
        r"$p_{\mathrm{mix}}(v) = \sum_k\ w_k\ p_k(v)$",
        "",
        r"product of experts — average the log-probabilities",
        r"$p_{\mathrm{PoE}}(v) \propto \prod_k\ p_k(v)^{w_k}$   (consensus, veto)",
        "",
        r"softmax ignores shifts, so for raw logits $z_k$:",
        r"$\mathrm{softmax}(\Sigma_k\, w_k z_k) = p_{\mathrm{PoE}}$",
        r"the mixture needs log_softmax first",
        "",
        r"precondition: index $v$ is the same token in every model",
    ], fontsize=11, spacing=0.083)

    # [0,1] Example 1
    ax = fig.add_subplot(gs[0, 1])
    positions = np.arange(3)
    width = 0.2
    for offset, values, label, color in [(-1.5, p1, "model 1", BLUE_LIGHT), (-0.5, p2, "model 2", MUTED),
                                         (0.5, p_mix, "mixture", BLUE), (1.5, p_poe, "product of experts", AQUA)]:
        ax.bar(positions + offset * width, values, width=width * 0.92, color=color, label=label, zorder=2)
        for x, v in zip(positions + offset * width, values):
            ax.text(x, v + 0.015, f"{v:.3g}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(positions, ["a", "b", "c"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("probability")
    ax.set_xlabel("token")
    ax.set_title("Example 1: hedge or consensus")
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper left", fontsize=9, ncol=2)

    # [0,2] perplexities
    ax = fig.add_subplot(gs[0, 2])
    labels = ["A", "B", "C", "mix", "PoE", "mix\nEM", "PoE\nfit", "mix\nscr.", "PoE\nscr."]
    keys = ["A", "B", "C", "mix", "poe", "mix_em", "poe_fit", "mix_scrambled", "poe_scrambled"]
    values = [math.exp(L[k]) for k in keys]
    colors = [BLUE_LIGHT] * 3 + [AQUA] * 4 + [ORANGE] * 2
    ax.bar(range(len(values)), values, color=colors, zorder=2)
    for i, v in enumerate(values):
        ax.text(i, v + 0.04, f"{v:.2f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(values)), labels, fontsize=9)
    ax.set_ylim(5, max(values) + 0.7)
    ax.set_ylabel("test perplexity (axis from 5)")
    ax.set_title("Members, ensembles, C scrambled")
    ax.grid(axis="y", zorder=0)

    # [1,0] trace
    ax = fig.add_subplot(gs[1, 0])
    x = np.arange(len(r["trace_chars"]))
    for key, color in [("A", BLUE_LIGHT), ("B", MUTED), ("C", ORANGE)]:
        ax.plot(x, r["trace"][key], ":", color=color, linewidth=1.3, label=f"member {key}")
    ax.plot(x, r["trace"]["PoE"], "-o", color=AQUA, markersize=3, linewidth=2, label="PoE")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 3)
    ax.set_xticks(x, ["␣" if c == " " else ("↵" if c == "\n" else c) for c in r["trace_chars"]], fontsize=8)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("p(actual next character)")
    ax.set_title("What each model gave the true next character")
    ax.grid(axis="y")
    ax.legend(loc="lower left", fontsize=8.5, ncol=4)

    # [1,1] gain vs disagreement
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

    # [1,2] remember
    em = r["em_weights"]
    fit = r["poe_weights"]
    panel(fig.add_subplot(gs[1, 2]), "What the numbers say", [
        f"best member {best:.3f} → PoE {L['poe']:.3f} nats per character",
        f"A+B alone, two seeds of one architecture: {L['AB_poe']:.3f}",
        r"never worse than the average member",
        r"(Jensen for the mixture, AM–GM for PoE)",
        "",
        f"EM weights A, B, C: {em[0]:.2f}, {em[1]:.2f}, {em[2]:.2f}",
        f"free PoE weights: {fit[0]:.2f}, {fit[1]:.2f}, {fit[2]:.2f}  (C below 0)",
        "",
        f"C scrambled: PoE {L['poe_scrambled']:.3f}, no error raised",
        f"same compute, one model (A, 3,000 steps): {L['A_3000']:.3f}",
        r"→ a tool for trained models, not a substitute for scale",
    ], fontsize=10.5, spacing=0.078)

    _save(fig, folder=PYTORCH / "img", name="04_ensembling.png")


if __name__ == "__main__":
    sheet()
