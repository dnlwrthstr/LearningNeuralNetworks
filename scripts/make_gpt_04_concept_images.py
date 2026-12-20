#!/usr/bin/env python3
"""Concept sheet for 01_gpt/04_words_into_numbers.ipynb.

Recomputes every number on the sheet from the notebook's data, seeds and hyperparameters
(character vocabulary of Tiny Shakespeare, word and byte-pair tokenizers, the count bigram,
two neural n-gram models with windows of 3 and 8 characters trained with Adam for 10,000 steps,
scored on the shared protocol of 20 batches of 64 validation windows drawn with seed 1234)
and checks them against the values the notebook prints. Counting results are deterministic
and checked exactly (to the printed digits); trained quantities are checked within a
tolerance, since BLAS differences between numpy versions can change late digits. The values
are the NOTEBOOK constants below, copied into this script because committed notebooks carry
no outputs: update them when the notebook's printed numbers change.

Writes 01_gpt/img/04_words_into_numbers.png. numpy and matplotlib only; training takes about a
minute on a laptop CPU. Set CONCEPT_CACHE=<dir> to cache the computed results between runs
while iterating on the layout (the cache never goes into the repo).

Run from anywhere:  python scripts/make_gpt_04_concept_images.py
"""
import os
import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np

from viz_style import (REPO, INK, INK2, MUTED, BLUE, BLUE_LIGHT, ORANGE, AQUA, dataset_path,
                       new_figure, grid, panel)
from viz_style import save as _save

GPT = REPO / "01_gpt"

# Values printed by the executed notebook (CPU, numpy 1.26).
NOTEBOOK = {
    "vocab_size": 65, "n_train": 1_003_854, "n_val": 111_540,
    "word_types": 13_716, "word_tokens": 226_489, "unseen_word_share": 0.052,
    "bpe_tokens_per_char_500": 0.421, "bpe_tokens_per_char_100": 0.609,
    "uniform": 4.1744, "bigram": 2.4396, "bigram_full": 2.4819,
    "k3": 1.7714, "k8": 1.6796, "k3_full": 1.8069, "k8_full": 1.7271,
    "params_k3": 36_953, "params_k8": 67_673,
    "block_norm_oldest": 9.10, "block_norm_newest": 45.28,
}
TOLERANCE = 0.03          # nats, for trained losses
NORM_TOLERANCE = 1.0      # for the W1 block norms


def exact(name, value, digits):
    assert round(value, digits) == round(NOTEBOOK[name], digits), f"{name}: computed {value}, notebook {NOTEBOOK[name]}"


def close(name, value, tolerance=TOLERANCE):
    assert abs(value - NOTEBOOK[name]) <= tolerance, f"{name}: computed {value:.4f}, notebook {NOTEBOOK[name]:.4f}"


# ================================================================ compute
def compute():
    text = dataset_path(GPT, "tinyshakespeare.txt").read_text(encoding="utf-8")
    chars = sorted(set(text))
    V = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = np.array([stoi[ch] for ch in text], dtype=np.int64)
    split_at = int(0.9 * len(data))
    train_data, val_data = data[:split_at], data[split_at:]
    train_text, val_text = text[:split_at], text[split_at:]

    # words (section 4.3)
    pattern = r"[A-Za-z']+|[^A-Za-z'\s]"
    train_words = re.findall(pattern, train_text)
    val_words = re.findall(pattern, val_text)
    known = set(train_words)
    unseen_share = np.mean([w not in known for w in val_words])

    # byte-pair encoding (section 4.3), same tie-break and whitespace rule as the notebook
    def merge_pair(seq, left, right, new_id):
        hits = np.flatnonzero((seq[:-1] == left) & (seq[1:] == right))
        if left == right:
            kept = []
            for position in hits:
                if not kept or position != kept[-1] + 1:
                    kept.append(position)
            hits = np.array(kept, dtype=np.int64)
        out = seq.copy()
        out[hits] = new_id
        return np.delete(out, hits + 1)

    token_strings = list(chars)
    seq = train_data.copy()
    bpe_lengths = [len(seq)]
    for _ in range(500):
        n_tokens = len(token_strings)
        has_space = np.array([any(ch.isspace() for ch in t) for t in token_strings])
        codes = seq[:-1] * n_tokens + seq[1:]
        allowed = ~has_space[seq[1:]]
        counts = np.bincount(codes[allowed], minlength=n_tokens * n_tokens)
        first = np.argmax(allowed & (counts[codes] == counts.max()))
        left, right = int(seq[first]), int(seq[first + 1])
        token_strings.append(token_strings[left] + token_strings[right])
        seq = merge_pair(seq, left, right, n_tokens)
        bpe_lengths.append(len(seq))
    bpe_tokens_per_char = np.array(bpe_lengths) / len(train_text)

    # the shared protocol and the bigram (section 4.4)
    eval_rng = np.random.default_rng(1234)
    contexts, targets = [], []
    for _ in range(20):
        starts = eval_rng.integers(0, len(val_data) - 8, size=64)
        contexts.append(np.stack([val_data[s:s + 8] for s in starts]))
        targets.append(val_data[starts + 8])
    eval_contexts, eval_targets = np.concatenate(contexts), np.concatenate(targets)
    positions = np.arange(8, len(val_data))
    full_contexts = np.stack([val_data[p - 8:p] for p in positions])
    full_targets = val_data[positions]

    bigram_counts = np.zeros((V, V))
    np.add.at(bigram_counts, (train_data[:-1], train_data[1:]), 1)
    bigram_P = (bigram_counts + 1) / (bigram_counts + 1).sum(axis=1, keepdims=True)
    bigram = -np.log(bigram_P[eval_contexts[:, -1], eval_targets]).mean()
    bigram_full = -np.log(bigram_P[full_contexts[:, -1], full_targets]).mean()

    # the neural n-gram model (sections 4.5-4.7)
    def init_params(k, d, hidden, seed):
        init_rng = np.random.default_rng(seed)
        return {"E": init_rng.normal(0.0, 0.3, (V, d)),
                "W1": init_rng.normal(0.0, 1.0, (k * d, hidden)) / np.sqrt(k * d),
                "b1": np.zeros(hidden),
                "W2": init_rng.normal(0.0, 1.0, (hidden, V)) * 0.01,
                "b2": np.zeros(V)}

    def forward(params, ctx):
        x = params["E"][ctx].reshape(len(ctx), -1)
        h = np.tanh(x @ params["W1"] + params["b1"])
        return h @ params["W2"] + params["b2"], (ctx, x, h)

    def cross_entropy(logits, y):
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        return -log_probs[np.arange(len(y)), y].mean()

    def backward(params, cache, logits, y):
        ctx, x, h = cache
        B, k = ctx.shape
        d = params["E"].shape[1]
        shifted = logits - logits.max(axis=1, keepdims=True)
        dz = np.exp(shifted)
        dz /= dz.sum(axis=1, keepdims=True)
        dz[np.arange(B), y] -= 1.0
        dz /= B
        grads = {"W2": h.T @ dz, "b2": dz.sum(axis=0)}
        da = (dz @ params["W2"].T) * (1.0 - h ** 2)
        grads["W1"] = x.T @ da
        grads["b1"] = da.sum(axis=0)
        dx = da @ params["W1"].T
        dE = np.zeros_like(params["E"])
        np.add.at(dE, ctx.reshape(-1), dx.reshape(B * k, d))
        grads["E"] = dE
        return grads

    def evaluate(params, ctx, y, batch=8192):
        k = params["W1"].shape[0] // params["E"].shape[1]
        total = 0.0
        for i in range(0, len(y), batch):
            logits, _ = forward(params, ctx[i:i + batch, -k:])
            total += cross_entropy(logits, y[i:i + batch]) * len(y[i:i + batch])
        return total / len(y)

    def train(k, d=24, hidden=256, steps=10_000, batch_size=256, lr=3e-3, seed=0):
        params = init_params(k, d, hidden, seed)
        m = {n: np.zeros_like(p) for n, p in params.items()}
        v = {n: np.zeros_like(p) for n, p in params.items()}
        batch_rng = np.random.default_rng(seed + 100)
        curve = []
        for t in range(1, steps + 1):
            step_lr = lr if t <= 0.8 * steps else lr / 10
            starts = batch_rng.integers(0, len(train_data) - k, size=batch_size)
            ctx = train_data[starts[:, None] + np.arange(k)]
            y = train_data[starts + k]
            logits, cache = forward(params, ctx)
            grads = backward(params, cache, logits, y)
            for n in params:
                m[n] = 0.9 * m[n] + (1 - 0.9) * grads[n]
                v[n] = 0.999 * v[n] + (1 - 0.999) * grads[n] ** 2
                params[n] -= step_lr * (m[n] / (1 - 0.9 ** t)) / (np.sqrt(v[n] / (1 - 0.999 ** t)) + 1e-8)
            if t % 250 == 0:
                curve.append((t, evaluate(params, eval_contexts, eval_targets)))
        return params, curve

    models, curves = {}, {}
    for k in [3, 8]:
        models[k], curves[k] = train(k)
        print("trained k =", k)

    E = models[8]["E"]
    char_counts = np.bincount(train_data, minlength=V)
    frequent = [i for i in range(V) if char_counts[i] >= 1000]
    centred = E[frequent] - E[frequent].mean(axis=0)
    _, S, Vt = np.linalg.svd(centred, full_matrices=False)
    coords = centred @ Vt[:2].T
    unit = E / np.linalg.norm(E, axis=1, keepdims=True)
    cosine = unit @ unit.T

    return dict(
        V=V, n_train=len(train_data), n_val=len(val_data),
        word_types=len(known), word_tokens=len(train_words), unseen_share=unseen_share,
        bpe_tokens_per_char=bpe_tokens_per_char,
        uniform=np.log(V), bigram=bigram, bigram_full=bigram_full,
        losses={k: evaluate(models[k], eval_contexts, eval_targets) for k in models},
        losses_full={k: evaluate(models[k], full_contexts, full_targets) for k in models},
        n_params={k: sum(p.size for p in models[k].values()) for k in models},
        curves=curves,
        pca_coords=coords, pca_chars=[chars[i] for i in frequent],
        explained=S[:2] ** 2 / np.sum(S ** 2),
        cos_pairs={pair: cosine[stoi[pair[0]], stoi[pair[1]]] for pair in [("t", "T"), ("a", "A"), (".", "?"), (" ", "\n")]},
        block_norms=np.linalg.norm(models[8]["W1"].reshape(8, 24, 256), axis=(1, 2)),
        initial_block_norms=np.linalg.norm(init_params(8, 24, 256, 0)["W1"].reshape(8, 24, 256), axis=(1, 2)),
    )


def cached(compute_fn):
    cache_dir = os.environ.get("CONCEPT_CACHE")
    if not cache_dir:
        return compute_fn()
    path = Path(cache_dir) / "gpt_04.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    result = compute_fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(result))
    return result


# ================================================================ sheet
def sheet():
    r = cached(compute)
    for name in ["vocab_size", "n_train", "n_val", "word_types", "word_tokens"]:
        key = {"vocab_size": "V"}.get(name, name)
        assert r[key] == NOTEBOOK[name], f"{name}: computed {r[key]}, notebook {NOTEBOOK[name]}"
    exact("unseen_word_share", r["unseen_share"], 3)
    exact("bpe_tokens_per_char_500", r["bpe_tokens_per_char"][500], 3)
    exact("bpe_tokens_per_char_100", r["bpe_tokens_per_char"][100], 3)
    exact("uniform", r["uniform"], 4)
    exact("bigram", r["bigram"], 4)
    exact("bigram_full", r["bigram_full"], 4)
    for k in [3, 8]:
        close(f"k{k}", r["losses"][k])
        close(f"k{k}_full", r["losses_full"][k])
        assert r["n_params"][k] == NOTEBOOK[f"params_k{k}"]
    close("block_norm_oldest", r["block_norms"][0], NORM_TOLERANCE)
    close("block_norm_newest", r["block_norms"][-1], NORM_TOLERANCE)

    L = {"uniform": r["uniform"], "bigram": r["bigram"], "k3": r["losses"][3], "k8": r["losses"][8]}
    fig = new_figure("Words into numbers",
                     "Tokens → learned embeddings → a neural n-gram model that predicts the next character of Shakespeare: "
                     f"{L['uniform']:.2f} → {L['k8']:.2f} nats per character")
    gs = grid(fig)

    # [0,0] formulas
    panel(fig.add_subplot(gs[0, 0]), "From symbols to vectors", [
        r"ASCII: 'n' = 110 ≈ 1.12 × 'b' — a fake order",
        r"one-hot $\mathbf{e}_i \in \mathbb{R}^{V}$: all symbols √2 apart",
        r"embedding = lookup: $\mathbf{e}_i^{\top} E = E[i]$,  $E \in \mathbb{R}^{V\times d}$",
        r"gradient: scatter-add into the rows used",
        "",
        r"neural n-gram (Bengio et al. 2003), window $k$:",
        r"$\mathbf{x} = [E[x_{t-k}], \ldots, E[x_{t-1}]] \in \mathbb{R}^{kd}$",
        r"$\hat{\mathbf{p}} = \mathrm{softmax}(\tanh(\mathbf{x}W_1 + \mathbf{b}_1)\,W_2 + \mathbf{b}_2)$",
        r"loss $-\ln \hat{p}_{\mathrm{next}}$;  gradient $\hat{\mathbf{p}} - \mathbf{y}$ at the top",
        "",
        f"V = {r['V']}, d = 24, H = 256 hidden units:",
        f"{r['n_params'][3]:,} parameters (k = 3), {r['n_params'][8]:,} (k = 8)",
    ], fontsize=11, spacing=0.078)

    # [0,1] tokenizers
    ax = fig.add_subplot(gs[0, 1])
    vocab_axis = r["V"] + np.arange(len(r["bpe_tokens_per_char"]))
    ax.plot(vocab_axis, r["bpe_tokens_per_char"], color=BLUE, linewidth=2.2, label="BPE, 0–500 merges")
    word_tpc = r["word_tokens"] / r["n_train"]
    ax.scatter([r["V"]], [1.0], color=ORANGE, s=60, zorder=3, label="characters")
    ax.scatter([r["word_types"]], [word_tpc], color=AQUA, s=60, zorder=3, label="words")
    ax.annotate(f"{r['V']} characters: 1.00", (r["V"], 1.0), xytext=(8, 4),
                textcoords="offset points", fontsize=9, color=INK2)
    bpe_end = r["bpe_tokens_per_char"][-1]
    ax.annotate(f"565 tokens: {bpe_end:.2f} per character", (565, bpe_end), xytext=(-40, -26),
                textcoords="offset points", fontsize=9, color=INK2, ha="center")
    ax.annotate(f"{r['word_types']:,} words: {word_tpc:.2f}\n"
                f"{r['unseen_share']:.0%} of val words unseen", (r["word_types"], word_tpc), xytext=(-10, 22),
                textcoords="offset points", fontsize=9, color=INK2, ha="right")
    ax.set_xscale("log")
    ax.set_xlim(40, 40_000)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("vocabulary size (log scale)")
    ax.set_ylabel("tokens per character")
    ax.set_title("Tokenizers: vocabulary vs length")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9)

    # [0,2] losses
    ax = fig.add_subplot(gs[0, 2])
    names = ["uniform", "bigram\n(counts)", "neural\nk = 3", "neural\nk = 8"]
    values = [L["uniform"], L["bigram"], L["k3"], L["k8"]]
    colors = [MUTED, BLUE_LIGHT, AQUA, BLUE]
    ax.bar(range(4), values, color=colors, width=0.62, zorder=2)
    for i, v in enumerate(values):
        ax.text(i, v + 0.06, f"{v:.3f}", ha="center", fontsize=10, color=INK)
        ax.text(i, v / 2, f"ppl {np.exp(v):.1f}", ha="center", fontsize=9, color="white" if i != 0 else INK)
    ax.set_xticks(range(4), names)
    ax.set_ylim(0, 4.8)
    ax.set_ylabel("validation loss (nats per character)")
    ax.set_title("Shared protocol: 20 × 64 windows")
    ax.grid(axis="y", zorder=0)

    # [1,0] PCA of the embeddings
    ax = fig.add_subplot(gs[1, 0])
    groups = [("lowercase vowel", lambda c: c in "aeiou", ORANGE),
              ("lowercase consonant", lambda c: c.islower() and c not in "aeiou", BLUE),
              ("uppercase", lambda c: c.isupper(), AQUA),
              ("punctuation, space, newline", lambda c: not c.isalpha(), INK2)]
    coords = r["pca_coords"]
    for name, test, color in groups:
        rows = [i for i, c in enumerate(r["pca_chars"]) if test(c)]
        ax.scatter(coords[rows, 0], coords[rows, 1], color=color, s=16, alpha=0.55, label=name)
        for i in rows:
            label = {" ": "␣", "\n": "\\n"}.get(r["pca_chars"][i], r["pca_chars"][i])
            ax.text(coords[i, 0], coords[i, 1], label, fontsize=9, color=color, ha="left", va="bottom")
    ax.set_xlabel(f"PC 1 ({r['explained'][0]:.0%} of variance)")
    ax.set_ylabel(f"PC 2 ({r['explained'][1]:.0%})")
    ax.set_title("Learned embeddings (k = 8), 53 frequent characters")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=7.5, ncol=2, handletextpad=0.2, columnspacing=0.6)

    # [1,1] weight per window position
    ax = fig.add_subplot(gs[1, 1])
    positions = np.arange(8)
    ax.bar(positions - 0.2, r["initial_block_norms"], width=0.4, color=BLUE_LIGHT, label="at initialization", zorder=2)
    ax.bar(positions + 0.2, r["block_norms"], width=0.4, color=BLUE, label="after training", zorder=2)
    ax.set_xticks(positions, [f"t−{8 - p}" for p in positions])
    ax.set_xlabel("window position (t−1 = just before the prediction)")
    ax.set_ylabel("norm of that position's block of $W_1$")
    ax.set_title("One fixed block of weights per position")
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper left", fontsize=9.5)

    # [1,2] what the numbers say
    cp = r["cos_pairs"]
    panel(fig.add_subplot(gs[1, 2]), "What the numbers say", [
        f"bigram {L['bigram']:.2f} → k = 3: {L['k3']:.2f} → k = 8: {L['k8']:.2f} nats",
        f"5 more characters of context: only {L['k3'] - L['k8']:.2f} nats better",
        "",
        f"cosine(t, T) = {cp[('t', 'T')]:.2f},  cosine(., ?) = {cp[('.', '?')]:.2f}",
        "nobody told the model about case or punctuation",
        "",
        "The problem it leaves:",
        "• nothing beyond the k-character window exists",
        "• each slot has its own weights, whatever it holds",
        f"• every extra character costs d·H = {24 * 256:,} parameters",
        "→ notebook 05: let the tokens look at each other",
    ], fontsize=10.5, spacing=0.078)

    _save(fig, folder=GPT / "img", name="04_words_into_numbers.png")


if __name__ == "__main__":
    sheet()
