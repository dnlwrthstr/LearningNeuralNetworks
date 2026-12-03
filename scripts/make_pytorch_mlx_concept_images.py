#!/usr/bin/env python3
"""Concept sheets for pytorch/ and mlx/ (a tiny network, a CNN on digits, a minimal language model).

One page per notebook that summarizes its central idea. Every number is computed here from
the same data, seeds, hyperparameters and training runs the notebook uses, and is checked with
asserts against the values the notebook prints. Committed notebooks carry no outputs, so those
values are copied into this script as constants: when a notebook's printed numbers change,
update them here too. Training on a GPU (Apple MPS for PyTorch,
Metal for MLX) is not bit-for-bit reproducible across library versions, so trained quantities
are checked within a small tolerance; everything deterministic is checked exactly.

The PyTorch sheets show each project mapped to the prerequisites notebooks that built its
pieces by hand; the MLX sheets show the translation (functional gradients, parameter trees,
lazy evaluation, channels-last convolutions, additive masks) and the cross-checks of their
results against numpy and the PyTorch runs.

Images are written to pytorch/img/ and mlx/img/. Needs torch and mlx (Anaconda has both).
Training takes about four minutes in all. Set CONCEPT_CACHE=<dir> to cache the computed
results between runs while iterating on the layout (the cache never goes into the repo).

GPU training is not reproducible, so redrawing a sheet that shows trained results (the 03
sheets' samples, for example) changes its image even when nothing on it should. To redraw only
the sheets you changed, name them: an MLX sheet still runs the matching PyTorch computation it
compares against, but writes only its own image.

Run from anywhere:  python scripts/make_pytorch_mlx_concept_images.py              (all six)
                    python scripts/make_pytorch_mlx_concept_images.py mlx_03 pytorch_01
"""
import math
import os
import pickle
import time
from functools import partial
from pathlib import Path

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch

from viz_style import (REPO, SURFACE, INK, INK2, MUTED, GRID, CARD, BLUE, BLUE_LIGHT, ORANGE, AQUA,
                       SEQ, new_figure, grid, heat, panel)
from viz_style import save as _save

PYTORCH = REPO / "pytorch"
MLX = REPO / "mlx"
save_pytorch = partial(_save, folder=PYTORCH / "img")
save_mlx = partial(_save, folder=MLX / "img")

ORANGE_LIGHT = "#f8c9b3"
AQUA_LIGHT = "#b4e6d2"
CLASS_COLORS = [BLUE, ORANGE, AQUA]
REGION_CMAP = ListedColormap([BLUE_LIGHT, ORANGE_LIGHT, AQUA_LIGHT])
MNIST_URL_NOTE = "mnist.npz from data/ or ~/.keras/datasets (the notebooks' loader)"


# ================================================================ caching
_RESULTS = {}


def cached(name, compute):
    """Run compute() once per process (the MLX sheets reuse the PyTorch runs) or, when
    CONCEPT_CACHE is set, reuse its pickled result across runs."""
    if name not in _RESULTS:
        _RESULTS[name] = _cached_on_disk(name, compute)
    return _RESULTS[name]


def _cached_on_disk(name, compute):
    folder = os.environ.get("CONCEPT_CACHE")
    if not folder:
        return compute()
    path = Path(folder) / f"{name}.pkl"
    if path.exists():
        with open(path, "rb") as handle:
            return pickle.load(handle)
    result = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(result, handle)
    return result


def close(value, notebook_value, tol):
    """Trained quantities: equal to the notebook's printed value within a tolerance."""
    return abs(value - notebook_value) <= tol


# ================================================================ drawing helpers
def stack_diagram(ax, rows, title, tag_color=ORANGE):
    """Vertical flow of rounded boxes: (name, detail, tag, fill) per row, arrows between."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(title)
    n = len(rows)
    h = 1.0 / n
    for i, (name, detail, tag, fill) in enumerate(rows):
        y = 1 - (i + 0.5) * h
        ax.add_patch(FancyBboxPatch((0.0, y - 0.34 * h), 0.76, 0.68 * h,
                                    boxstyle="round,pad=0,rounding_size=0.015",
                                    facecolor=fill, edgecolor="none"))
        ax.text(0.02, y, name, va="center", fontsize=10.5, weight="bold", color=INK)
        ax.text(0.74, y, detail, va="center", ha="right", fontsize=9.5, color=INK2, family="monospace")
        if tag:
            ax.text(0.79, y, tag, va="center", ha="left", fontsize=10, color=tag_color, weight="bold")
        if i < n - 1:
            ax.annotate("", xy=(0.38, y - 0.66 * h + 0.002), xytext=(0.38, y - 0.34 * h),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, linewidth=1.1, mutation_scale=9))


def multi_bars(ax, categories, series, title, ylabel, fmt="{:.0%}", ylim=None, legend_loc="upper right",
               label_size=8.5, log=False, width=0.8):
    """Grouped bars: series = [(name, values, color), ...] with value labels."""
    positions = np.arange(len(categories))
    k = len(series)
    bar_w = width / k
    for s, (name, values, color) in enumerate(series):
        offset = (s - (k - 1) / 2) * bar_w
        ax.bar(positions + offset, values, width=bar_w * 0.92, color=color, label=name, zorder=2)
        if fmt:
            for p, v in zip(positions, values):
                y_text = v * 1.25 if log else v + (ylim[1] if ylim else max(map(max, [x[1] for x in series]))) * 0.015
                ax.text(p + offset, y_text, fmt.format(v), ha="center", va="bottom", fontsize=label_size,
                        color=INK, rotation=0)
    ax.set_xticks(positions, categories)
    if log:
        ax.set_yscale("log")
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", zorder=0)
    ax.legend(loc=legend_loc, fontsize=9.5)


def cell_title(fig, cell, text, dy=0.035):
    pos = cell.get_position(fig)
    fig.text((pos.x0 + pos.x1) / 2, pos.y1 + dy, text, ha="center", va="center", fontsize=13, weight="bold")


def image_tile(ax, image, cmap, vmin=None, vmax=None, label=None):
    ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if label:
        ax.set_title(label, fontsize=8.5, pad=2, weight="normal", color=INK2)


def mosaic(tiles, gap, columns=4):
    """Lay out equally sized 2-D tiles in a grid separated by NaN gaps (drawn as the background)."""
    n, h, w = tiles.shape
    rows = int(np.ceil(n / columns))
    out = np.full((rows * h + (rows - 1) * gap, columns * w + (columns - 1) * gap), np.nan)
    for i, tile in enumerate(tiles):
        r0, c0 = (i // columns) * (h + gap), (i % columns) * (w + gap)
        out[r0:r0 + h, c0:c0 + w] = tile
    return out


def tex_safe(text):
    return text.replace("$", r"\$")


# ================================================================ shared data
def make_spiral(rng, points_per_class=100, n_classes=3, noise=0.2):
    """Notebook 08's three spirals, verbatim (the PyTorch and MLX notebooks copy it)."""
    X = np.zeros((points_per_class * n_classes, 2))
    y = np.zeros(points_per_class * n_classes, dtype=int)
    for k in range(n_classes):
        idx = range(points_per_class * k, points_per_class * (k + 1))
        radius = np.linspace(0.0, 1.0, points_per_class)
        angle = np.linspace(k * 4, (k + 1) * 4, points_per_class) + rng.normal(scale=noise, size=points_per_class)
        X[idx] = np.c_[radius * np.sin(angle), radius * np.cos(angle)]
        y[idx] = k
    return X, y


def spiral_split(rng):
    X_np, y_np = make_spiral(rng)
    order = rng.permutation(len(y_np))
    X_np, y_np = X_np[order], y_np[order]
    n_train = int(0.8 * len(y_np))
    return X_np[:n_train], y_np[:n_train], X_np[n_train:], y_np[n_train:]


def numpy_forward_backward(params, X, labels):
    """Notebook 08's forward and backward passes, verbatim (weights in (inputs, outputs) layout)."""
    N = len(labels)
    Z1 = X @ params["W1"] + params["b1"]
    A1 = np.maximum(0.0, Z1)
    Z2 = A1 @ params["W2"] + params["b2"]
    shifted = Z2 - Z2.max(axis=1, keepdims=True)
    probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(N), labels]).mean()
    Y = np.zeros_like(probs)
    Y[np.arange(N), labels] = 1.0
    dZ2 = (probs - Y) / N
    dW2, db2 = A1.T @ dZ2, dZ2.sum(axis=0)
    dA1 = dZ2 @ params["W2"].T
    dZ1 = dA1 * (Z1 > 0)
    dW1, db1 = X.T @ dZ1, dZ1.sum(axis=0)
    return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}


SPIRAL_GRID = np.meshgrid(np.linspace(-1.3, 1.3, 250), np.linspace(-1.3, 1.3, 250))


def load_mnist(folder):
    for candidate in (folder / "data" / "mnist.npz", Path.home() / ".keras" / "datasets" / "mnist.npz"):
        if candidate.exists():
            return np.load(candidate)
    raise FileNotFoundError("run the notebook once to download " + MNIST_URL_NOTE)


def cross_correlate_2d(image, kernel, padding=0):
    """Notebook 09's vectorized 2-D cross-correlation."""
    from numpy.lib.stride_tricks import sliding_window_view
    image = np.pad(np.asarray(image, dtype=float), padding)
    patches = sliding_window_view(image, kernel.shape)
    return np.einsum("ijuv,uv->ij", patches, kernel)


SOBEL_X = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
SOBEL_Y = SOBEL_X.T
SHIFTS = (("unshifted", (0, 0)), ("right 3 px", (3, 0)), ("down 3 px", (0, 3)), ("right 5 px", (5, 0)))


def receptive_field_by_formula(layers):
    """Notebook 09's recursion r <- r + (k - 1) j, j <- j s over (kernel, stride) pairs."""
    r, j, sizes = 1, 1, []
    for k, s in layers:
        r, j = r + (k - 1) * j, j * s
        sizes.append(r)
    return sizes


def load_corpus(folder):
    return (folder / "data" / "tinyshakespeare.txt").read_text(encoding="utf-8")


def bigram_baseline(train_data, val_data, vocab_size):
    counts = np.ones((vocab_size, vocab_size))
    np.add.at(counts, (train_data[:-1], train_data[1:]), 1)
    probs = counts / counts.sum(axis=1, keepdims=True)
    return float(-np.log(probs[val_data[:-1], val_data[1:]]).mean())


def unigram_entropy(train_data, vocab_size):
    unigram = np.bincount(train_data, minlength=vocab_size) / len(train_data)
    return float(-np.sum(unigram[unigram > 0] * np.log(unigram[unigram > 0])))


def gpt_parameter_parts(V, T, d, L):
    """Example 4 of PyTorch notebook 03, part by part."""
    attention = 4 * d * d
    mlp = d * 4 * d + 4 * d + 4 * d * d + d
    norms = 2 * 2 * d
    return {"token embedding": V * d, "position embedding": T * d, "attention": L * attention,
            "MLP": L * mlp, "LayerNorms": L * norms + 2 * d, "head": d * V + V}


# ================================================================ PyTorch 01: compute
def compute_pytorch_01():
    import copy
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import TensorDataset, DataLoader

    rng = np.random.default_rng(42)
    torch.manual_seed(0)
    Xtr, ytr, Xte, yte = spiral_split(rng)
    X_train, y_train = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.int64)
    X_test, y_test = torch.tensor(Xte, dtype=torch.float32), torch.tensor(yte, dtype=torch.int64)

    # 4.2: accumulation
    a, b, c = (torch.tensor(v, requires_grad=True) for v in (2.0, -1.0, 3.0))
    accumulated = []
    for _ in range(2):
        ((a * b + c) ** 2).backward()
        accumulated.append([a.grad.item(), b.grad.item(), c.grad.item()])
    assert accumulated == [[-2.0, 4.0, 2.0], [-4.0, 8.0, 4.0]]

    def build_model(n_hidden=64, seed=0):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(2, n_hidden), nn.ReLU(), nn.Linear(n_hidden, 3))
        for layer in model:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)
        return model

    model = build_model()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 387

    # 4.4: notebook 08's hand example
    tiny = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 2))
    with torch.no_grad():
        tiny[0].weight.copy_(torch.tensor(np.array([[1.0, -1.0], [0.0, 0.25]]).T, dtype=torch.float32))
        tiny[0].bias.zero_()
        tiny[2].weight.copy_(torch.eye(2))
        tiny[2].bias.zero_()
    tiny_loss = F.cross_entropy(tiny(torch.tensor([[1.0, 2.0]])), torch.tensor([1]))
    tiny_loss.backward()
    tiny_dW1 = tiny[0].weight.grad.T.numpy().copy()
    assert f"{tiny_loss.item():.3f}" == "1.313"
    assert np.allclose(tiny_dW1, [[0.731, 0], [1.462, 0]], atol=5e-4)

    # 4.5: autograd against notebook 08's backward on 8 points
    params_np = {"W1": model[0].weight.detach().numpy().T.astype(np.float64),
                 "b1": model[0].bias.detach().numpy().astype(np.float64),
                 "W2": model[2].weight.detach().numpy().T.astype(np.float64),
                 "b2": model[2].bias.detach().numpy().astype(np.float64)}
    X_batch, y_batch = X_train[:8], y_train[:8]
    loss_np, grads_np = numpy_forward_backward(params_np, X_batch.numpy().astype(np.float64), y_batch.numpy())
    model.zero_grad()
    loss_torch = F.cross_entropy(model(X_batch), y_batch)
    loss_torch.backward()
    grads_torch = {"W1": model[0].weight.grad.T.numpy(), "b1": model[0].bias.grad.numpy(),
                   "W2": model[2].weight.grad.T.numpy(), "b2": model[2].bias.grad.numpy()}
    grad_diffs = {k: float(np.abs(grads_np[k] - grads_torch[k]).max()) for k in grads_np}
    assert f"{loss_np:.6f}" == "1.164225" and f"{loss_torch.item():.6f}" == "1.164225"
    assert all(d < 1e-7 for d in grad_diffs.values())

    # 4.6 / 4.7: training, SGD then Adam
    def accuracy(m, X, y):
        m.eval()
        with torch.no_grad():
            return (m(X).argmax(dim=1) == y).float().mean().item()

    def train(m, optimizer, epochs, batch_size, snapshot_epochs=()):
        loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
        loss_fn = nn.CrossEntropyLoss()
        history = {"loss": [], "train_acc": [], "test_acc": []}
        snapshots = {}
        for epoch in range(epochs):
            if epoch in snapshot_epochs:
                snapshots[epoch] = copy.deepcopy(m.state_dict())
            m.train()
            for X_b, y_b in loader:
                optimizer.zero_grad()
                loss = loss_fn(m(X_b), y_b)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                history["loss"].append(loss_fn(m(X_train), y_train).item())
            history["train_acc"].append(accuracy(m, X_train, y_train))
            history["test_acc"].append(accuracy(m, X_test, y_test))
        snapshots[epochs] = copy.deepcopy(m.state_dict())
        return history, snapshots

    model = build_model()
    history, snapshots = train(model, torch.optim.SGD(model.parameters(), lr=0.5), 300, 32, (0, 10, 50))
    model_adam = build_model()
    history_adam, _ = train(model_adam, torch.optim.Adam(model_adam.parameters(), lr=0.01), 300, 32)
    assert f"{history['loss'][0]:.4f}" == "0.7262" and f"{history['loss'][-1]:.4f}" == "0.0592"
    assert f"{history['train_acc'][-1]:.1%}" == "97.9%" and f"{history['test_acc'][-1]:.1%}" == "100.0%"
    assert f"{history_adam['loss'][-1]:.4f}" == "0.0227"

    gx, gy = SPIRAL_GRID
    grid_points = torch.tensor(np.c_[gx.ravel(), gy.ravel()], dtype=torch.float32)
    grid_classes = {}
    for epoch, state in snapshots.items():
        snap = build_model()
        snap.load_state_dict(state)
        with torch.no_grad():
            grid_classes[epoch] = snap(grid_points).argmax(dim=1).numpy().reshape(gx.shape)
    with torch.no_grad():
        logits_train = model(X_train).numpy()
    return dict(X_train=Xtr, y_train=ytr, X_test=Xte, y_test=yte, accumulated=accumulated,
                tiny_loss=tiny_loss.item(), loss_np=loss_np, grad_diffs=grad_diffs, history=history,
                history_adam=history_adam, grid_classes=grid_classes, logits_train=logits_train,
                n_params=n_params)


# ================================================================ PyTorch 01: sheet
def spiral_regions(ax, classes, X, y, title):
    gx, gy = SPIRAL_GRID
    ax.contourf(gx, gy, classes, levels=[-0.5, 0.5, 1.5, 2.5], cmap=REGION_CMAP)
    for k, color in enumerate(CLASS_COLORS):
        ax.scatter(X[y == k, 0], X[y == k, 1], s=16, color=color, edgecolor=INK, linewidth=0.4, zorder=3,
                   label=f"class {k}")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_title(title)


def sheet_pytorch_01():
    r = cached("pytorch_01", compute_pytorch_01)
    h, ha = r["history"], r["history_adam"]

    fig = new_figure("Notebook 08's spiral network, one PyTorch call per hand-built piece",
                     "nn.Linear (02) → nn.ReLU (03) → CrossEntropyLoss (07); loss.backward() is notebook 06's "
                     "autograd; optimizer.step() is notebook 05's p ← p − η∇p")
    gs = grid(fig, top=0.83, wspace=0.32, hspace=0.42)

    ax = fig.add_subplot(gs[0, 0])
    stack_diagram(ax, [
        ("input x", "(N, 2)", "", CARD),
        ("nn.Linear(2, 64)", "W (64, 2) + b", "nb 02", BLUE_LIGHT),
        ("nn.ReLU()", "max(0, z)", "nb 03", BLUE_LIGHT),
        ("nn.Linear(64, 3)", "W (3, 64) + b", "nb 02", BLUE_LIGHT),
        ("logits", "(N, 3)", "", CARD),
        ("CrossEntropyLoss", "−log softmax", "nb 07", ORANGE_LIGHT),
        ("loss.backward()", ".grad", "nb 04, 06", ORANGE_LIGHT),
        ("optimizer.step()", "SGD lr 0.5", "nb 05", ORANGE_LIGHT),
    ], f"nn.Sequential: {r['n_params']} parameters, as in nb 08")

    ax = fig.add_subplot(gs[0, 1])
    spiral_regions(ax, r["grid_classes"][300], r["X_train"], r["y_train"],
                   f"After 300 epochs: train {h['train_acc'][-1]:.1%}, test {h['test_acc'][-1]:.0%}")

    ax = fig.add_subplot(gs[0, 2])
    epochs = np.arange(1, 301)
    ax.semilogy(epochs, h["loss"], color=BLUE, linewidth=2.2, label=f"SGD, lr 0.5 → {h['loss'][-1]:.4f}")
    ax.semilogy(epochs, ha["loss"], color=ORANGE, linewidth=2.2, label=f"Adam, lr 0.01 → {ha['loss'][-1]:.4f}")
    ax.axhline(np.log(3), color=MUTED, linestyle=":", linewidth=1.5)
    ax.text(300, np.log(3) * 1.12, "ln 3: uniform guessing", ha="right", fontsize=9.5, color=INK2)
    ax.set_xlabel("epoch")
    ax.set_ylabel("mean cross-entropy (log scale)")
    ax.set_ylim(0.012, 2.2)
    ax.grid(True, which="major")
    ax.legend(loc="lower left", fontsize=9.5)
    ax.set_title("Swapping the optimizer is one line")

    ax = fig.add_subplot(gs[1, 0])
    names = ["W1", "b1", "W2", "b2"]
    diffs = [r["grad_diffs"][k] for k in names]
    ax.bar(range(4), diffs, width=0.6, color=BLUE, zorder=2)
    for k, v in enumerate(diffs):
        ax.text(k, v * 1.3, f"{v:.1e}", ha="center", fontsize=9.5)
    ax.axhline(np.finfo(np.float32).eps, color=ORANGE, linestyle="--", linewidth=1.5)
    ax.text(3.45, np.finfo(np.float32).eps * 1.35, "float32 epsilon 1.2e-07", ha="right", fontsize=9.5, color=ORANGE)
    ax.set_yscale("log")
    ax.set_ylim(1e-10, 1e-6)
    ax.set_xticks(range(4), ["dW₁", "db₁", "dW₂", "db₂"])
    ax.set_ylabel("max |numpy − autograd|")
    ax.grid(axis="y", zorder=0)
    ax.set_title(f"autograd = nb 08's backward (batch of 8, loss {r['loss_np']:.6f})", fontsize=12)

    ax = fig.add_subplot(gs[1, 1])
    logits = r["logits_train"]
    u, v = logits[:, 0] - logits[:, 2], logits[:, 1] - logits[:, 2]
    for k, color in enumerate(CLASS_COLORS):
        ax.scatter(u[r["y_train"] == k], v[r["y_train"] == k], s=16, color=color, edgecolor=INK, linewidth=0.4,
                   zorder=3, label=f"class {k}")
    limit = 1.1 * max(np.abs(u).max(), np.abs(v).max())
    ax.plot([0, limit], [0, limit], color=INK, linewidth=1.3)
    ax.plot([0, 0], [-limit, 0], color=INK, linewidth=1.3)
    ax.plot([-limit, 0], [0, 0], color=INK, linewidth=1.3)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.set_xlabel("u = z₀ − z₂")
    ax.set_ylabel("v = z₁ − z₂")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=9, handletextpad=0.2)
    ax.set_title("Hidden layer unrolls the spirals into wedges")

    a1, a2 = r["accumulated"]
    panel(fig.add_subplot(gs[1, 2]), "No new mathematics, new names", [
        f"Hand example of nb 08: loss {r['tiny_loss']:.3f}, the same dW",
        "after transposing: nn.Linear stores W as (out, in).",
        "",
        "Gradients accumulate (nb 06), hence zero_grad():",
        f"`(ab + c)² → .grad {a1[0]:g}, {a1[1]:g}, {a1[2]:g}`",
        f"`again      → .grad {a2[0]:g}, {a2[1]:g}, {a2[2]:g}`",
        "",
        "The loop, per mini-batch of a shuffled DataLoader:",
        "`optimizer.zero_grad()`",
        "`loss_fn(model(X_b), y_b).backward()`",
        "`optimizer.step()`",
    ], fontsize=12, spacing=0.078)
    save_pytorch(fig, name="01_tiny_network.png")


# ================================================================ PyTorch 02: compute
def compute_pytorch_02():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import TensorDataset, DataLoader

    torch.manual_seed(0)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    raw = load_mnist(PYTORCH)
    x_train_raw, y_train_raw, x_test_raw, y_test_raw = raw["x_train"], raw["y_train"], raw["x_test"], raw["y_test"]
    MEAN, STD = 0.1307, 0.3081

    def to_tensor(images, labels):
        x = torch.tensor((images / 255.0 - MEAN) / STD, dtype=torch.float32).unsqueeze(1)
        return x, torch.tensor(labels, dtype=torch.int64)

    X_train, y_train = to_tensor(x_train_raw[:50000], y_train_raw[:50000])
    X_val, y_val = to_tensor(x_train_raw[50000:], y_train_raw[50000:])
    X_test, y_test = to_tensor(x_test_raw, y_test_raw)

    sobel = nn.Conv2d(1, 2, 3, padding=1, bias=False)
    with torch.no_grad():
        sobel.weight[0, 0] = torch.tensor(SOBEL_X, dtype=torch.float32)
        sobel.weight[1, 0] = torch.tensor(SOBEL_Y, dtype=torch.float32)
        torch_maps = sobel(X_train[:1])[0].numpy()
    numpy_maps = np.stack([cross_correlate_2d(X_train[0, 0].numpy(), k, padding=1) for k in (SOBEL_X, SOBEL_Y)])
    sobel_diff = float(np.abs(torch_maps - numpy_maps).max())
    assert f"{sobel_diff:.1e}" == "1.1e-06"

    def build_cnn(seed=0):
        torch.manual_seed(seed)
        return nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10))

    def build_dense(seed=0):
        torch.manual_seed(seed)
        return nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 128), nn.ReLU(), nn.Linear(128, 10))

    count = lambda m: sum(p.numel() for p in m.parameters())
    cnn = build_cnn()
    layer_params = {name: count(module) for name, module in cnn.named_children() if count(module)}
    assert list(layer_params.values()) == [160, 4640, 200832, 1290] and count(cnn) == 206922
    assert count(build_dense()) == 101770

    def evaluate(model, X, y, batch_size=1000):
        model.eval()
        total_loss, correct = 0.0, 0
        with torch.no_grad():
            for start in range(0, len(y), batch_size):
                xb, yb = X[start:start + batch_size].to(device), y[start:start + batch_size].to(device)
                logits = model(xb)
                total_loss += F.cross_entropy(logits, yb, reduction="sum").item()
                correct += (logits.argmax(dim=1) == yb).sum().item()
        return total_loss / len(y), correct / len(y)

    def train(model, epochs, batch_size=128, lr=1e-3):
        model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
        history = {"train_loss": [], "val_loss": [], "val_acc": []}
        for _ in range(epochs):
            model.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                F.cross_entropy(model(xb), yb).backward()
                optimizer.step()
            train_loss, _ = evaluate(model, X_train, y_train)
            val_loss, val_acc = evaluate(model, X_val, y_val)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
        return history

    cnn = build_cnn()
    history_cnn = train(cnn, 5)
    dense = build_dense()
    history_dense = train(dense, 5)
    test_acc_cnn = evaluate(cnn, X_test, y_test)[1]
    test_acc_dense = evaluate(dense, X_test, y_test)[1]
    assert close(test_acc_cnn, 0.9899, 0.003) and close(test_acc_dense, 0.9756, 0.004)
    assert close(history_cnn["val_acc"][-1], 0.9884, 0.003)

    cnn.eval()
    with torch.no_grad():
        pred = torch.cat([cnn(X_test[s:s + 1000].to(device)).argmax(1).cpu() for s in range(0, 10000, 1000)]).numpy()
    confusion = np.zeros((10, 10), dtype=int)
    np.add.at(confusion, (y_test.numpy(), pred), 1)

    shift_results = {}
    for label, (dx, dy) in SHIFTS:
        shifted = torch.roll(X_test, shifts=(dy, dx), dims=(2, 3))
        shift_results[label] = (evaluate(cnn, shifted, y_test)[1], evaluate(dense, shifted, y_test)[1])
    assert close(shift_results["right 3 px"][0], 0.8882, 0.04) and close(shift_results["right 3 px"][1], 0.5516, 0.06)

    kernels = cnn[0].weight.detach().cpu().numpy()[:, 0]
    with torch.no_grad():
        maps = F.relu(cnn[0](X_test[7:8].to(device))).cpu().numpy()[0]
    return dict(sobel_diff=sobel_diff, layer_params=layer_params, n_cnn=count(cnn), n_dense=count(dense),
                history_cnn=history_cnn, history_dense=history_dense, test_acc_cnn=test_acc_cnn,
                test_acc_dense=test_acc_dense, confusion=confusion, shift_results=shift_results,
                kernels=kernels, maps=maps, example_image=x_test_raw[7], example_label=int(y_test_raw[7]))


# ================================================================ PyTorch 02: sheet
def sheet_pytorch_02():
    r = cached("pytorch_02", compute_pytorch_02)
    lp = list(r["layer_params"].values())
    rf = receptive_field_by_formula([(3, 1), (2, 2), (3, 1), (2, 2)])
    assert rf == [3, 4, 8, 10]
    errors_cnn = int(round((1 - r["test_acc_cnn"]) * 10000))
    errors_dense = int(round((1 - r["test_acc_dense"]) * 10000))
    conv_share = (lp[0] + lp[1]) / r["n_cnn"]

    fig = new_figure("A CNN on MNIST: notebook 09's convolution, learned instead of designed",
                     "two rounds of Conv2d(3×3) → ReLU → MaxPool2d(2), then the dense layers of notebook 08; "
                     f"{conv_share:.1%} of the parameters, most of the accuracy and its shift robustness")
    gs = grid(fig, top=0.83, wspace=0.34, hspace=0.45)

    ax = fig.add_subplot(gs[0, 0])
    stack_diagram(ax, [
        ("input", "(1, 28, 28)", "", CARD),
        ("Conv2d 16 × 3×3, ReLU", f"{lp[0]:,} p.", "nb 09", BLUE_LIGHT),
        ("MaxPool2d(2)", "(16, 14, 14)", "nb 09", BLUE_LIGHT),
        ("Conv2d 32 × 3×3, ReLU", f"{lp[1]:,} p.", "nb 09", BLUE_LIGHT),
        ("MaxPool2d(2)", "(32, 7, 7)", "nb 09", BLUE_LIGHT),
        ("Flatten", "(1568,)", "", CARD),
        ("Linear 128, ReLU", f"{lp[2]:,} p.", "nb 08", ORANGE_LIGHT),
        ("Linear 10 → loss", f"{lp[3]:,} p.", "nb 07", ORANGE_LIGHT),
    ], f"LeNet-style, {r['n_cnn']:,} parameters")

    sub = gs[0, 1].subgridspec(1, 2, wspace=0.08)
    kernels = r["kernels"]
    limit = np.abs(kernels).max()
    image_tile(fig.add_subplot(sub[0, 0]), mosaic(kernels, gap=1), "RdBu_r", -limit, limit)
    image_tile(fig.add_subplot(sub[0, 1]), mosaic(r["maps"], gap=3), SEQ)
    cell_title(fig, gs[0, 1], "conv1: 16 learned kernels and their maps")
    pos = gs[0, 1].get_position(fig)
    fig.text(pos.x0 + pos.width * 0.21, pos.y0 - 0.025, "kernels (red +, blue −)", ha="center", fontsize=10, color=INK2)
    fig.text(pos.x0 + pos.width * 0.79, pos.y0 - 0.025, f"maps of a test {r['example_label']}", ha="center",
             fontsize=10, color=INK2)

    ax = fig.add_subplot(gs[0, 2])
    epochs = np.arange(1, 6)
    ax.plot(epochs, np.array(r["history_cnn"]["val_acc"]) * 100, "o-", color=BLUE, linewidth=2.2, label="CNN")
    ax.plot(epochs, np.array(r["history_dense"]["val_acc"]) * 100, "s-", color=ORANGE, linewidth=2.2,
            label="dense 784 → 128 → 10")
    ax.set_xticks(epochs)
    ax.set_ylim(94.8, 99.6)
    ax.set_xlabel("epoch (Adam, lr 10⁻³, batch 128)")
    ax.set_ylabel("validation accuracy (%)")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=9.5)
    ax.text(1.0, 99.25, f"test: CNN {r['test_acc_cnn']:.2%} ({errors_cnn} errors),\n"
                        f"dense {r['test_acc_dense']:.2%} ({errors_dense} errors)", fontsize=9.5, color=INK, va="top")
    ax.set_title("Five epochs, 50,000 training digits")

    ax = fig.add_subplot(gs[1, 0])
    labels = [label for label, _ in SHIFTS]
    multi_bars(ax, labels, [("CNN", [r["shift_results"][l][0] for l in labels], BLUE),
                            ("dense", [r["shift_results"][l][1] for l in labels], ORANGE)],
               "Shifted test digits: weight sharing pays", "test accuracy", ylim=(0, 1.12), label_size=8.5)
    ax.set_xlabel("every test image rolled by")

    ax = fig.add_subplot(gs[1, 1])
    off = r["confusion"] - np.diag(np.diag(r["confusion"]))
    worst = np.unravel_index(off.argmax(), off.shape)
    labels_cm = [[str(v) if v else "" for v in row] for row in off]
    heat(ax, off, [str(i) for i in range(10)], [str(i) for i in range(10)],
         f"The CNN's {off.sum()} test errors", "true digit", "predicted digit", labels=labels_cm,
         highlight_cells=[worst], fontsize=8.5)

    panel(fig.add_subplot(gs[1, 2]), "Every layer is notebook 09", [
        "nn.Conv2d is its cross-correlation, no flip:",
        f"Sobel kernels vs numpy, max diff {r['sobel_diff']:.1e}",
        r"Output $\lfloor (H + 2p - k)/s \rfloor + 1$ = 28 (k = 3, p = 1)",
        r"Parameters $k^2 C_{in} C_{out} + C_{out}$: 160 and 4,640",
        "",
        r"Receptive field $r \leftarrow r + (k-1)\,j$, $j \leftarrow j\,s$:",
        f"{rf[0]} → {rf[1]} → {rf[2]} → {rf[3]} px (conv, pool, conv, pool)",
        "",
        f"Most common error: true {worst[0]} read as {worst[1]} ({off[worst]}×)",
    ], fontsize=12, spacing=0.085)
    save_pytorch(fig, name="02_cnn_digits.png")


# ================================================================ PyTorch 03: compute
def compute_pytorch_03():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(0)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    text = load_corpus(PYTORCH)
    chars = sorted(set(text))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.int64)
    split_at = int(0.9 * len(data))
    train_data, val_data = data[:split_at], data[split_at:]
    assert len(text) == 1_115_394 and vocab_size == 65 and len(train_data) == 1_003_854

    def get_batch(split, batch_size, block_size):
        source = train_data if split == "train" else val_data
        starts = torch.randint(0, len(source) - block_size - 1, (batch_size,))
        x = torch.stack([source[s:s + block_size] for s in starts])
        y = torch.stack([source[s + 1:s + block_size + 1] for s in starts])
        return x.to(device), y.to(device)

    class CausalSelfAttention(nn.Module):
        def __init__(self, d_model, n_heads, block_size):
            super().__init__()
            self.n_heads, self.d_head = n_heads, d_model // n_heads
            self.W_Q = nn.Linear(d_model, d_model, bias=False)
            self.W_K = nn.Linear(d_model, d_model, bias=False)
            self.W_V = nn.Linear(d_model, d_model, bias=False)
            self.W_O = nn.Linear(d_model, d_model, bias=False)
            self.register_buffer("causal_mask", torch.tril(torch.ones(block_size, block_size, dtype=torch.bool)))

        def forward(self, x, return_attention=False):
            B, T, d = x.shape
            q = self.W_Q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
            k = self.W_K(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
            v = self.W_V(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
            scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)
            scores = scores.masked_fill(~self.causal_mask[:T, :T], float("-inf"))
            weights = F.softmax(scores, dim=-1)
            out = self.W_O((weights @ v).transpose(1, 2).reshape(B, T, d))
            return (out, weights) if return_attention else out

    class MLP(nn.Module):
        def __init__(self, d_model):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

        def forward(self, x):
            return self.net(x)

    class Block(nn.Module):
        def __init__(self, d_model, n_heads, block_size):
            super().__init__()
            self.ln1 = nn.LayerNorm(d_model)
            self.attention = CausalSelfAttention(d_model, n_heads, block_size)
            self.ln2 = nn.LayerNorm(d_model)
            self.mlp = MLP(d_model)

        def forward(self, x):
            x = x + self.attention(self.ln1(x))
            return x + self.mlp(self.ln2(x))

    class GPT(nn.Module):
        def __init__(self, vocab_size, d_model, n_heads, n_layers, block_size):
            super().__init__()
            self.block_size = block_size
            self.token_embedding = nn.Embedding(vocab_size, d_model)
            self.position_embedding = nn.Embedding(block_size, d_model)
            self.blocks = nn.Sequential(*[Block(d_model, n_heads, block_size) for _ in range(n_layers)])
            self.ln_final = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab_size)

        def forward(self, tokens):
            B, T = tokens.shape
            x = self.token_embedding(tokens) + self.position_embedding(torch.arange(T, device=tokens.device))
            return self.head(self.ln_final(self.blocks(x)))

        @torch.no_grad()
        def generate(self, tokens, max_new_tokens, temperature=1.0):
            self.eval()
            for _ in range(max_new_tokens):
                logits = self(tokens[:, -self.block_size:])[:, -1, :] / temperature
                next_token = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
                tokens = torch.cat([tokens, next_token], dim=1)
            return tokens

    @torch.no_grad()
    def estimate_loss(model, split, batches=40, batch_size=64):
        model.eval()
        losses = []
        for _ in range(batches):
            x, y = get_batch(split, batch_size, model.block_size)
            logits = model(x)
            losses.append(F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item())
        model.train()
        return float(np.mean(losses))

    CONFIG = dict(vocab_size=vocab_size, d_model=128, n_heads=4, n_layers=4, block_size=128)
    n_params = sum(p.numel() for p in GPT(**CONFIG).parameters())
    assert n_params == 824_385 == sum(gpt_parameter_parts(65, 128, 128, 4).values())

    train_np, val_np = train_data.numpy(), val_data.numpy()
    bigram_loss = bigram_baseline(train_np, val_np, vocab_size)
    unigram_h = unigram_entropy(train_np, vocab_size)
    assert f"{bigram_loss:.3f}" == "2.482"

    torch.manual_seed(0)
    model = GPT(**CONFIG).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    history = {"step": [], "train": [], "val": []}
    model.train()
    start = time.time()
    for step in range(1, 3001):
        x, y = get_batch("train", 64, model.block_size)
        loss = F.cross_entropy(model(x).view(-1, vocab_size), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 250 == 0:
            history["step"].append(step)
            history["train"].append(estimate_loss(model, "train"))
            history["val"].append(estimate_loss(model, "val"))
    print(f"  PyTorch GPT trained in {time.time() - start:.0f} s, val loss {history['val'][-1]:.3f} (notebook 1.566)")
    assert close(history["val"][-1], 1.566, 0.04) and close(history["val"][0], 2.232, 0.08)

    prompt = torch.tensor([[stoi[ch] for ch in "ROMEO:\n"]], device=device)
    samples = {}
    for temperature in (0.5, 1.0):
        torch.manual_seed(1)
        samples[temperature] = "".join(itos[int(t)] for t in model.generate(prompt, 300, temperature)[0])
    torch.manual_seed(1)
    untrained = GPT(**CONFIG).to(device)
    samples["untrained"] = "".join(itos[int(t)] for t in untrained.generate(prompt, 120, 1.0)[0])

    snippet = "the king and queen"
    tokens = torch.tensor([[stoi[ch] for ch in snippet]], device=device)
    model.eval()
    maps = []
    with torch.no_grad():
        x = model.token_embedding(tokens) + model.position_embedding(torch.arange(len(snippet), device=device))
        for block in model.blocks:
            attended, weights = block.attention(block.ln1(x), return_attention=True)
            maps.append(weights[0].cpu().numpy())
            x = x + attended
            x = x + block.mlp(block.ln2(x))

    # loss at each position of the window: how much each extra character of context helps
    torch.manual_seed(0)
    per_position = []
    with torch.no_grad():
        for _ in range(40):
            x, y = get_batch("val", 64, 128)
            logits = model(x)
            per_position.append(F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1), reduction="none")
                                .view(64, 128).mean(0).cpu().numpy())
    return dict(n_params=n_params, bigram_loss=bigram_loss, unigram_entropy=unigram_h, history=history,
                samples=samples, maps=maps, snippet=snippet, per_position=np.mean(per_position, axis=0))


# ================================================================ PyTorch 03: sheet
def sample_lines(sample, n_lines, width=46):
    lines = []
    for line in sample.split("\n"):
        lines.append(tex_safe(line if len(line) <= width else line[:width - 1] + "…"))
        if len(lines) == n_lines:
            break
    return lines


def attention_pair(fig, cell, maps, snippet, picks, title):
    sub = cell.subgridspec(1, 2, wspace=0.12)
    labels = [ch if ch != " " else "␣" for ch in snippet]
    for col, (layer, head, caption) in enumerate(picks):
        ax = fig.add_subplot(sub[0, col])
        ax.imshow(maps[layer][head], cmap=SEQ, vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks(range(len(labels)), labels, fontsize=7.5)
        ax.set_yticks(range(len(labels)), labels if col == 0 else [""] * len(labels), fontsize=7.5)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(caption, fontsize=10, weight="normal", color=INK2, pad=4)
        ax.set_anchor("N")
        if col == 0:
            ax.set_ylabel("query position")
        ax.set_xlabel("key position", fontsize=9.5)
    cell_title(fig, cell, title)


def sheet_pytorch_03():
    r = cached("pytorch_03", compute_pytorch_03)
    h = r["history"]
    uniform = math.log(65)
    final_val = h["val"][-1]
    parts = gpt_parameter_parts(65, 128, 128, 4)

    fig = new_figure("A minimal language model: notebook 10's blocks predict the next character",
                     r"$p(x_1,\ldots,x_n) = \Pi_t\, p(x_t \mid x_{<t})$;  loss = mean $-\log p$(next char),  "
                     f"perplexity $e^{{loss}}$: 65 uniform → {math.exp(r['bigram_loss']):.1f} bigram → "
                     f"{math.exp(final_val):.2f} transformer")
    gs = grid(fig, top=0.83, wspace=0.34, hspace=0.45)

    ax = fig.add_subplot(gs[0, 0])
    stack_diagram(ax, [
        ("tokens (B, T)", "64 × 128 chars", "", CARD),
        ("token + position emb.", f"{parts['token embedding'] + parts['position embedding']:,} p.", "nb 02", BLUE_LIGHT),
        ("4 × LN → causal attn", f"{parts['attention']:,} p.", "nb 10", BLUE_LIGHT),
        ("4 × LN → MLP 4d, GELU", f"{parts['MLP']:,} p.", "nb 08", BLUE_LIGHT),
        ("final LayerNorm", "(B, T, 128)", "nb 10", BLUE_LIGHT),
        ("Linear head 128 → 65", f"{parts['head']:,} p.", "nb 02", ORANGE_LIGHT),
        ("cross-entropy, AdamW", "3,000 steps", "nb 07, 05", ORANGE_LIGHT),
    ], f"A small GPT: {r['n_params']:,} parameters")

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(h["step"], h["train"], "o-", color=BLUE, linewidth=2, markersize=4.5, label="training")
    ax.plot(h["step"], h["val"], "s--", color=ORANGE, linewidth=2, markersize=4.5, label="validation")
    for level, label, color in ((uniform, f"uniform, ln 65 = {uniform:.2f}", MUTED),
                                (r["unigram_entropy"], f"unigram entropy {r['unigram_entropy']:.2f}", AQUA),
                                (r["bigram_loss"], f"bigram {r['bigram_loss']:.2f}", INK2)):
        ax.axhline(level, color=color, linestyle=":", linewidth=1.6)
        ax.text(3000, level + 0.06, label, ha="right", fontsize=9.5, color=INK2)
    ax.set_ylim(1.0, 4.5)
    ax.set_xlabel("training step (batch 64 windows × 128 chars)")
    ax.set_ylabel("cross-entropy (nats per character)")
    ax.grid(True)
    ax.legend(loc="center right", fontsize=9.5, bbox_to_anchor=(1.0, 0.55))
    ax.set_title(f"Past the bigram by step 250; val {final_val:.3f} at 3,000")

    ax = fig.add_subplot(gs[0, 2])
    pp = r["per_position"]
    positions = np.arange(1, len(pp) + 1)
    ax.plot(positions, pp, color=BLUE, linewidth=2)
    ax.axhline(r["bigram_loss"], color=INK2, linestyle=":", linewidth=1.6)
    ax.text(128, r["bigram_loss"] + 0.05, "bigram", ha="right", fontsize=9.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128], ["1", "2", "4", "8", "16", "32", "64", "128"])
    ax.set_xlabel("characters of context the position can see (log scale)")
    ax.set_ylabel("mean validation loss at that position")
    ax.grid(True)
    ax.text(1.12, pp[0], f"{pp[0]:.2f} from one character", fontsize=9.5, va="center")
    ax.text(127, pp[-1] + 0.15, f"{pp[-1]:.2f}", fontsize=9.5, ha="right")
    ax.set_title("One window = 128 predictions; context helps")

    attention_pair(fig, gs[1, 0], r["maps"], r["snippet"],
                   [(0, 1, "block 0, head 1"), (3, 2, "block 3, head 2")],
                   "Causal attention on 'the king and queen'")

    panel(fig.add_subplot(gs[1, 1]), "Sampling at temperature 0.5", [
        f"`{line}`" for line in sample_lines(r["samples"][0.5], 9)
    ], fontsize=11.5, spacing=0.083)

    panel(fig.add_subplot(gs[1, 2]), "Temperature 1.0, and untrained", [
        f"`{line}`" for line in sample_lines(r["samples"][1.0], 6)
    ] + ["", "Untrained, same prompt:"] + [f"`{line}`" for line in sample_lines(r["samples"]["untrained"], 2)[1:]],
        fontsize=11.5, spacing=0.083)
    save_pytorch(fig, name="03_language_model.png")


# ================================================================ MLX 01: compute
def compute_mlx_01():
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten, tree_map

    rng = np.random.default_rng(42)
    mx.random.seed(0)
    Xtr, ytr, Xte, yte = spiral_split(rng)
    X_train, y_train = mx.array(Xtr, dtype=mx.float32), mx.array(ytr, dtype=mx.int32)
    X_test, y_test = mx.array(Xte, dtype=mx.float32), mx.array(yte, dtype=mx.int32)

    # 4.2: gradients as return values
    grad_f = mx.grad(lambda a, b, c: (a * b + c) ** 2, argnums=(0, 1, 2))
    calls = [[g.item() for g in grad_f(mx.array(2.0), mx.array(-1.0), mx.array(3.0))] for _ in range(2)]
    assert calls == [[-2.0, 4.0, 2.0], [-2.0, 4.0, 2.0]]

    def build_model(n_hidden=64, seed=0):
        mx.random.seed(seed)
        model = nn.Sequential(nn.Linear(2, n_hidden), nn.ReLU(), nn.Linear(n_hidden, 3))
        he = nn.init.he_normal()
        for layer in model.layers:
            if isinstance(layer, nn.Linear):
                layer.weight = he(layer.weight)
                layer.bias = mx.zeros_like(layer.bias)
        mx.eval(model.parameters())
        return model

    def loss_fn(model, X, y):
        return nn.losses.cross_entropy(model(X), y, reduction="mean")

    model = build_model()
    tree_shapes = tree_map(lambda p: p.shape, model.parameters())
    flat_names = [name for name, _ in tree_flatten(model.parameters())]
    assert sum(p.size for _, p in tree_flatten(model.parameters())) == 387

    params_np = {"W1": np.array(model.layers[0].weight, dtype=np.float64).T,
                 "b1": np.array(model.layers[0].bias, dtype=np.float64),
                 "W2": np.array(model.layers[2].weight, dtype=np.float64).T,
                 "b2": np.array(model.layers[2].bias, dtype=np.float64)}
    loss_np, grads_np = numpy_forward_backward(params_np, Xtr[:8].astype(np.float32).astype(np.float64), ytr[:8])
    loss_mlx, grads = nn.value_and_grad(model, loss_fn)(model, X_train[:8], y_train[:8])
    grads_mlx = {"W1": np.array(grads["layers"][0]["weight"]).T, "b1": np.array(grads["layers"][0]["bias"]),
                 "W2": np.array(grads["layers"][2]["weight"]).T, "b2": np.array(grads["layers"][2]["bias"])}
    grad_diffs = {k: float(np.abs(grads_np[k] - grads_mlx[k]).max()) for k in grads_np}
    assert f"{loss_np:.6f}" == "1.053602" and f"{loss_mlx.item():.6f}" == "1.053602"
    assert all(d < 1e-7 for d in grad_diffs.values())

    def batches(X, y, batch_size):
        perm = mx.array(rng.permutation(len(y)))
        for start in range(0, len(y), batch_size):
            idx = perm[start:start + batch_size]
            yield X[idx], y[idx]

    def accuracy(model, X, y):
        return (mx.argmax(model(X), axis=1) == y).mean().item()

    def record(history, model):
        history["loss"].append(loss_fn(model, X_train, y_train).item())
        history["train_acc"].append(accuracy(model, X_train, y_train))
        history["test_acc"].append(accuracy(model, X_test, y_test))

    model = build_model()
    optimizer = optim.SGD(learning_rate=0.5)
    loss_and_grad = nn.value_and_grad(model, loss_fn)
    history = {"loss": [], "train_acc": [], "test_acc": []}
    for _ in range(300):
        for X_b, y_b in batches(X_train, y_train, 32):
            _, g = loss_and_grad(model, X_b, y_b)
            optimizer.update(model, g)
            mx.eval(model.parameters(), optimizer.state)
        record(history, model)
    assert f"{history['loss'][0]:.4f}" == "0.7935" and f"{history['loss'][-1]:.4f}" == "0.0607"
    assert f"{history['test_acc'][-1]:.1%}" == "100.0%"

    def train_compiled(model, optimizer):
        loss_and_grad = nn.value_and_grad(model, loss_fn)
        state = [model.state, optimizer.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def step(X_b, y_b):
            loss, g = loss_and_grad(model, X_b, y_b)
            optimizer.update(model, g)
            return loss

        hist = {"loss": [], "train_acc": [], "test_acc": []}
        for _ in range(300):
            for X_b, y_b in batches(X_train, y_train, 32):
                step(X_b, y_b)
                mx.eval(state)
            record(hist, model)
        return hist

    history_c = train_compiled(build_model(), optim.SGD(learning_rate=0.5))
    history_adam = train_compiled(build_model(), optim.Adam(learning_rate=0.01))
    assert f"{history_c['loss'][-1]:.4f}" == "0.0620" and f"{history_adam['loss'][-1]:.4f}" == "0.0191"

    gx, gy = SPIRAL_GRID
    grid_points = mx.array(np.c_[gx.ravel(), gy.ravel()], dtype=mx.float32)
    grid_classes = np.array(mx.argmax(model(grid_points), axis=1)).reshape(gx.shape)
    return dict(X_train=Xtr, y_train=ytr, calls=calls,
                tree_shapes=tree_shapes, flat_names=flat_names, loss_np=loss_np, grad_diffs=grad_diffs,
                history=history, history_c=history_c, history_adam=history_adam,
                grid_classes=grid_classes)


# ================================================================ MLX 01: sheet
def sheet_mlx_01():
    r = cached("mlx_01", compute_mlx_01)
    t = cached("pytorch_01", compute_pytorch_01)
    h, ha = r["history"], r["history_adam"]
    agree = (r["grid_classes"] == t["grid_classes"][300]).mean()

    fig = new_figure("The spiral network in MLX: a gradient is a function's return value",
                     "loss, grads = nn.value_and_grad(model, loss_fn)(model, X, y);  optimizer.update(model, grads);  "
                     "mx.eval(model.parameters(), optimizer.state)")
    gs = grid(fig, top=0.83, wspace=0.32, hspace=0.45)

    ax = fig.add_subplot(gs[0, 0])
    a1, a2 = t["accumulated"]
    c1, c2 = r["calls"]
    multi_bars(ax, ["∂L/∂a", "∂L/∂b", "∂L/∂c"],
               [("PyTorch .grad, 1st backward()", a1, BLUE_LIGHT), ("PyTorch .grad, 2nd backward()", a2, BLUE),
                ("mx.grad, 1st call", c1, AQUA_LIGHT), ("mx.grad, 2nd call", c2, AQUA)],
               "L = (ab + c)²: nothing accumulates", "gradient at a = 2, b = −1, c = 3", fmt="{:g}",
               ylim=(-5.5, 13), legend_loc="upper left", label_size=8.5)
    for container in ax.texts:
        x, y = container.get_position()
        if float(container.get_text()) < 0:
            container.set_position((x, float(container.get_text()) - 1.1))
    ax.axhline(0, color=MUTED, linewidth=0.8)

    ax = fig.add_subplot(gs[0, 1])
    names = ["W1", "b1", "W2", "b2"]
    multi_bars(ax, ["dW₁", "db₁", "dW₂", "db₂"],
               [("MLX value_and_grad", [r["grad_diffs"][k] for k in names], AQUA),
                ("PyTorch autograd", [t["grad_diffs"][k] for k in names], BLUE)],
               "Both equal notebook 08's numpy backward", "max |numpy − framework| (8 points)", fmt=None,
               log=True, ylim=(1e-10, 1e-5), legend_loc="upper left")
    ax.axhline(np.finfo(np.float32).eps, color=ORANGE, linestyle="--", linewidth=1.5)
    ax.text(3.45, np.finfo(np.float32).eps * 1.35, "float32 epsilon", ha="right", fontsize=9.5, color=ORANGE)

    ax = fig.add_subplot(gs[0, 2])
    epochs = np.arange(1, 301)
    ax.semilogy(epochs, h["loss"], color=AQUA, linewidth=2.2, label=f"MLX SGD → {h['loss'][-1]:.4f}")
    ax.semilogy(epochs, t["history"]["loss"], color=BLUE, linewidth=1.6, linestyle="--",
                label=f"PyTorch SGD → {t['history']['loss'][-1]:.4f}")
    ax.semilogy(epochs, ha["loss"], color=ORANGE, linewidth=2.2, label=f"MLX Adam → {ha['loss'][-1]:.4f}")
    ax.semilogy(epochs, t["history_adam"]["loss"], color=INK2, linewidth=1.6, linestyle="--",
                label=f"PyTorch Adam → {t['history_adam']['loss'][-1]:.4f}")
    ax.set_xlabel("epoch (batch 32; SGD lr 0.5, Adam lr 0.01)")
    ax.set_ylabel("mean cross-entropy (log scale)")
    ax.set_ylim(0.012, 2.2)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9.5)
    ax.set_title("Different seeds, same destination")

    tree = r["tree_shapes"]["layers"]
    panel(fig.add_subplot(gs[1, 0]), "Parameters are a tree of arrays", [
        "`model.parameters() == {'layers': [`",
        f"`  {{'weight': {tree[0]['weight']}, 'bias': {tree[0]['bias']}}},`",
        f"`  {tree[1]},                    # ReLU`",
        f"`  {{'weight': {tree[2]['weight']}, 'bias': {tree[2]['bias']}}}]}}`",
        "grads come back in the same tree; tree_flatten:",
        "`" + ", ".join(r["flat_names"][:2]) + ", …`",
        "",
        "Weights are (out, in) as in PyTorch, one neuron",
        "per row: nb 08's (in, out) arrays get transposed.",
    ], fontsize=12, spacing=0.083)

    ax = fig.add_subplot(gs[1, 1])
    spiral_regions(ax, r["grid_classes"], r["X_train"], r["y_train"],
                   f"MLX after 300 epochs: test {h['test_acc'][-1]:.0%};\n"
                   f"same class as PyTorch on {agree:.1%} of the square")

    panel(fig.add_subplot(gs[1, 2]), "What the translation changes", [
        "No tape: mx.grad(f) returns a new function.",
        "No .grad, zero_grad(), no_grad(), retain_grad().",
        "",
        "Lazy arrays: c = a @ b only records the product;",
        "mx.eval(c), print or .item() runs the graph.",
        "Unified memory: no .to(device), no .cpu().",
        "",
        "No DataLoader: permutation + slices (nb 05).",
        "mx.compile traces the step once and replays the",
        "fused graph; model and optimizer are its state.",
    ], fontsize=12, spacing=0.083)
    save_mlx(fig, name="01_tiny_network.png")


# ================================================================ MLX 02: compute
def compute_mlx_02():
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    import torch

    rng = np.random.default_rng(42)
    mx.random.seed(0)
    raw = load_mnist(MLX)
    x_train_raw, y_train_raw, x_test_raw, y_test_raw = raw["x_train"], raw["y_train"], raw["x_test"], raw["y_test"]
    MEAN, STD = 0.1307, 0.3081

    def to_arrays(images, labels):
        x = mx.array(((images / 255.0 - MEAN) / STD).astype(np.float32))[..., None]
        return x, mx.array(labels.astype(np.int32))

    X_train, y_train = to_arrays(x_train_raw[:50000], y_train_raw[:50000])
    X_val, y_val = to_arrays(x_train_raw[50000:], y_train_raw[50000:])
    X_test, y_test = to_arrays(x_test_raw, y_test_raw)

    sobel = nn.Conv2d(1, 2, kernel_size=3, padding=1, bias=False)
    w = np.zeros((2, 3, 3, 1), dtype=np.float32)
    w[0, :, :, 0], w[1, :, :, 0] = SOBEL_X, SOBEL_Y
    sobel.weight = mx.array(w)
    mlx_maps = np.array(sobel(X_train[:1]))[0]
    numpy_maps = np.stack([cross_correlate_2d(np.array(X_train[:1])[0, :, :, 0], k, padding=1)
                           for k in (SOBEL_X, SOBEL_Y)], axis=-1)
    sobel_diff = float(np.abs(mlx_maps - numpy_maps).max())
    assert f"{sobel_diff:.1e}" == "1.2e-06"

    class Flatten(nn.Module):
        def __call__(self, x):
            return x.reshape(x.shape[0], -1)

    def build_cnn(seed=0):
        mx.random.seed(seed)
        model = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10))
        mx.eval(model.parameters())
        return model

    def build_dense(seed=0):
        mx.random.seed(seed)
        model = nn.Sequential(Flatten(), nn.Linear(28 * 28, 128), nn.ReLU(), nn.Linear(128, 10))
        mx.eval(model.parameters())
        return model

    count = lambda m: sum(p.size for _, p in tree_flatten(m.parameters()))
    cnn = build_cnn()
    trace = [("input", X_train[:64].shape)]
    h = X_train[:64]
    for layer in cnn.layers:
        h = layer(h)
        trace.append((layer.__class__.__name__, h.shape))
    assert count(cnn) == 206922 and count(build_dense()) == 101770
    assert cnn.layers[0].weight.shape == (16, 3, 3, 1) and cnn.layers[3].weight.shape == (32, 3, 3, 16)

    def loss_fn(model, X, y):
        return nn.losses.cross_entropy(model(X), y, reduction="mean")

    def evaluate(model, X, y, batch_size=2000):
        model.eval()
        total_loss, correct = 0.0, 0
        for start in range(0, len(y), batch_size):
            logits = model(X[start:start + batch_size])
            total_loss += nn.losses.cross_entropy(logits, y[start:start + batch_size], reduction="sum").item()
            correct += (mx.argmax(logits, axis=1) == y[start:start + batch_size]).sum().item()
        return total_loss / len(y), correct / len(y)

    def train(model, epochs, batch_size=128, lr=1e-3):
        optimizer = optim.Adam(learning_rate=lr)
        loss_and_grad = nn.value_and_grad(model, loss_fn)
        state = [model.state, optimizer.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def step(X_b, y_b):
            loss, grads = loss_and_grad(model, X_b, y_b)
            optimizer.update(model, grads)
            return loss

        history = {"train_loss": [], "val_loss": [], "val_acc": []}
        for _ in range(epochs):
            model.train()
            perm = mx.array(rng.permutation(len(y)))
            for start in range(0, len(y), batch_size):
                idx = perm[start:start + batch_size]
                step(X[idx], y[idx])
                mx.eval(state)
            history["train_loss"].append(evaluate(model, X, y)[0])
            val_loss, val_acc = evaluate(model, X_val, y_val)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
        return history

    X, y = X_train, y_train
    cnn = build_cnn()
    history_cnn = train(cnn, 5)
    dense = build_dense()
    history_dense = train(dense, 5)
    test_acc_cnn = evaluate(cnn, X_test, y_test)[1]
    test_acc_dense = evaluate(dense, X_test, y_test)[1]
    assert close(test_acc_cnn, 0.9906, 0.003) and close(test_acc_dense, 0.9747, 0.004)

    pred = np.concatenate([np.array(mx.argmax(cnn(X_test[s:s + 2000]), axis=1)) for s in range(0, 10000, 2000)])
    confusion = np.zeros((10, 10), dtype=int)
    np.add.at(confusion, (np.array(y_test), pred), 1)

    shift_results = {}
    for label, (dx, dy) in SHIFTS:
        shifted = mx.roll(X_test, shift=(dy, dx), axis=(1, 2))
        shift_results[label] = (evaluate(cnn, shifted, y_test)[1], evaluate(dense, shifted, y_test)[1])
    assert close(shift_results["right 3 px"][0], 0.9034, 0.04) and close(shift_results["right 3 px"][1], 0.5915, 0.06)

    # the trained MLX conv1, moved into a PyTorch Conv2d by transposing the weight: same feature maps
    w_mlx = np.array(cnn.layers[0].weight)
    conv_t = torch.nn.Conv2d(1, 16, 3, padding=1)
    with torch.no_grad():
        conv_t.weight.copy_(torch.tensor(w_mlx.transpose(0, 3, 1, 2)))
        conv_t.bias.copy_(torch.tensor(np.array(cnn.layers[0].bias)))
        maps_torch = conv_t(torch.tensor(np.array(X_test[7:8]).transpose(0, 3, 1, 2)))[0].numpy()
    maps_mlx = np.array(cnn.layers[0](X_test[7:8]))[0]
    torch_diff = float(np.abs(maps_mlx.transpose(2, 0, 1) - maps_torch).max())

    # receptive fields with mx.grad on the linearized prefix
    mx.random.seed(1)
    linear_copy = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.Identity(), nn.AvgPool2d(2),
                                nn.Conv2d(16, 32, 3, padding=1), nn.Identity(), nn.AvgPool2d(2))
    mx.eval(linear_copy.parameters())

    def receptive_field(prefix_layers, row, col):
        def unit(image):
            h = image
            for layer in prefix_layers:
                h = layer(h)
            return h[0, row, col, 0]
        return np.array(mx.grad(unit)(mx.zeros((1, 28, 28, 1))))[0, :, :, 0] != 0

    active_conv2 = receptive_field(linear_copy.layers[:4], 7, 7)
    active_final = receptive_field(linear_copy.layers, 3, 3)
    size = lambda a: (np.ptp(np.where(a)[0]) + 1, np.ptp(np.where(a)[1]) + 1)
    assert size(active_conv2) == (8, 8) and size(active_final) == (10, 10)

    return dict(sobel_diff=sobel_diff, mlx_maps=mlx_maps, digit=x_train_raw[0], trace=trace,
                history_cnn=history_cnn, history_dense=history_dense, test_acc_cnn=test_acc_cnn,
                test_acc_dense=test_acc_dense, confusion=confusion, shift_results=shift_results,
                torch_diff=torch_diff, active_conv2=active_conv2, active_final=active_final)


# ================================================================ MLX 02: sheet
def sheet_mlx_02():
    r = cached("mlx_02", compute_mlx_02)
    t = cached("pytorch_02", compute_pytorch_02)
    off_m = r["confusion"] - np.diag(np.diag(r["confusion"]))
    off_t = t["confusion"] - np.diag(np.diag(t["confusion"]))
    worst_m = np.unravel_index(off_m.argmax(), off_m.shape)
    worst_t = np.unravel_index(off_t.argmax(), off_t.shape)

    fig = new_figure("The same CNN in MLX: channels last, the same answers",
                     "images (N, H, W, C) and Conv2d weights (C_out, k, k, C_in): the PyTorch weight w.transpose(0, 2, 3, 1) "
                     "is the MLX weight; the cross-correlation itself is unchanged")
    gs = grid(fig, top=0.83, wspace=0.34, hspace=0.45)

    rows = [("input", "(64, 1, 28, 28)", "(64, 28, 28, 1)"), ("conv1", "(64, 16, 28, 28)", "(64, 28, 28, 16)"),
            ("pool", "(64, 16, 14, 14)", "(64, 14, 14, 16)"), ("conv2", "(64, 32, 14, 14)", "(64, 14, 14, 32)"),
            ("pool", "(64, 32, 7, 7)", "(64, 7, 7, 32)"), ("flatten", "(64, 1568) C·H·W", "(64, 1568) H·W·C")]
    mlx_shapes = [str(tuple(s)) for _, s in r["trace"]]
    assert [row[2] for row in rows[:5]] == [mlx_shapes[i] for i in (0, 1, 3, 4, 6)]
    assert mlx_shapes[7] == "(64, 1568)"
    panel(fig.add_subplot(gs[0, 0]), "Shape trace: PyTorch vs MLX", [
        "`stage    PyTorch (N,C,H,W)  MLX (N,H,W,C)`",
    ] + [f"`{s:<8} {p:<18} {m}`" for s, p, m in rows] + [
        "",
        "`conv1.weight (16, 1, 3, 3)   (16, 3, 3, 1)`",
        "MLX has no nn.Flatten: a two-line module;",
        "the flattened order differs, the Linear does not care.",
    ], fontsize=12, spacing=0.078)

    sub = gs[0, 1].subgridspec(1, 3, wspace=0.08)
    image_tile(fig.add_subplot(sub[0, 0]), r["digit"], "gray_r", label="training digit 0")
    lim = np.abs(r["mlx_maps"]).max()
    image_tile(fig.add_subplot(sub[0, 1]), r["mlx_maps"][:, :, 0], "RdBu_r", -lim, lim, label="Sobel x, MLX")
    image_tile(fig.add_subplot(sub[0, 2]), r["mlx_maps"][:, :, 1], "RdBu_r", -lim, lim, label="Sobel y, MLX")
    cell_title(fig, gs[0, 1], "nn.Conv2d is notebook 09's cross-correlation", dy=-0.04)
    pos = gs[0, 1].get_position(fig)
    fig.text((pos.x0 + pos.x1) / 2, pos.y0 + 0.045,
             f"max |MLX − numpy| = {r['sobel_diff']:.1e} (Sobel kernels)\n"
             f"trained conv1 moved into torch.nn.Conv2d: max diff {r['torch_diff']:.1e}",
             ha="center", va="center", fontsize=10.5, color=INK)

    ax = fig.add_subplot(gs[0, 2])
    epochs = np.arange(1, 6)
    for hist, color, style, label in ((r["history_cnn"], AQUA, "o-", "MLX CNN"),
                                      (t["history_cnn"], BLUE, "o--", "PyTorch CNN"),
                                      (r["history_dense"], ORANGE, "s-", "MLX dense"),
                                      (t["history_dense"], INK2, "s--", "PyTorch dense")):
        ax.plot(epochs, np.array(hist["val_acc"]) * 100, style, color=color, linewidth=2, markersize=5, label=label)
    ax.set_xticks(epochs)
    ax.set_ylim(94.8, 99.6)
    ax.set_xlabel("epoch (Adam, lr 10⁻³, batch 128)")
    ax.set_ylabel("validation accuracy (%)")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=9.5, ncol=2)
    ax.set_title("Two frameworks, two seeds, one curve")

    ax = fig.add_subplot(gs[1, 0])
    labels = [label for label, _ in SHIFTS]
    multi_bars(ax, labels, [("MLX CNN", [r["shift_results"][l][0] for l in labels], AQUA),
                            ("PyTorch CNN", [t["shift_results"][l][0] for l in labels], BLUE),
                            ("MLX dense", [r["shift_results"][l][1] for l in labels], ORANGE),
                            ("PyTorch dense", [t["shift_results"][l][1] for l in labels], ORANGE_LIGHT)],
               "mx.roll over axes (1, 2): same robustness", "test accuracy", fmt=None, ylim=(0, 1.15),
               legend_loc="upper right")
    ax.legend(loc="upper right", fontsize=9, ncol=2)
    ax.set_xlabel("every test image rolled by")

    ax = fig.add_subplot(gs[1, 1])
    field = r["active_conv2"].astype(float) + r["active_final"].astype(float)
    ax.imshow(field, cmap=ListedColormap([SURFACE, BLUE_LIGHT, BLUE]), vmin=-0.5, vmax=2.5, interpolation="nearest")
    ax.set_xticks(np.arange(-0.5, 28, 4), [])
    ax.set_yticks(np.arange(-0.5, 28, 4), [])
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(True)
    rows_c, cols_c = np.where(r["active_conv2"])
    rows_f, cols_f = np.where(r["active_final"])
    ax.text(cols_f.max() + 1.2, rows_f.min() - 0.3, "final-map unit (3, 3):\n10 × 10 pixels", fontsize=9.5,
            va="bottom", color=INK)
    ax.text(cols_c.max() + 1.2, rows_c.max() + 0.6, "conv2 unit (7, 7):\n8 × 8 pixels", fontsize=9.5, va="top",
            color=INK)
    ax.set_title("mx.grad(image ↦ one unit) ≠ 0 on its receptive field", fontsize=12)

    errors_m = int(round((1 - r["test_acc_cnn"]) * 10000))
    errors_t = int(round((1 - t["test_acc_cnn"]) * 10000))
    rf_mlx = [np.ptp(np.where(r[key])[0]) + 1 for key in ("active_conv2", "active_final")]
    rf_formula = receptive_field_by_formula([(3, 1), (2, 2), (3, 1), (2, 2)])
    panel(fig.add_subplot(gs[1, 2]), "MLX vs PyTorch notebook 02", [
        "`                 MLX      PyTorch`",
        f"`CNN test acc     {r['test_acc_cnn']:.2%}   {t['test_acc_cnn']:.2%}`",
        f"`  errors         {errors_m:<8} {errors_t}`",
        f"`dense test acc   {r['test_acc_dense']:.2%}   {t['test_acc_dense']:.2%}`",
        f"`top confusion    {worst_m[0]} → {worst_m[1]} ({off_m[worst_m]})  {worst_t[0]} → {worst_t[1]} ({off_t[worst_t]})`",
        f"`receptive field  {rf_mlx[0]}, {rf_mlx[1]}    {rf_formula[2]}, {rf_formula[3]}`",
        "",
        "Different initial weights and shuffles, the",
        "same architecture and the same conclusions.",
    ], fontsize=12, spacing=0.079)
    save_mlx(fig, name="02_cnn_digits.png")


# ================================================================ MLX 03: compute
def compute_mlx_03():
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    rng = np.random.default_rng(42)
    mx.random.seed(0)
    text = load_corpus(MLX)
    chars = sorted(set(text))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    encode = lambda s: np.array([stoi[ch] for ch in s], dtype=np.int32)
    decode = lambda tokens: "".join(itos[int(t)] for t in np.array(tokens).ravel())
    data = encode(text)
    split_at = int(0.9 * len(data))
    train_data, val_data = data[:split_at], data[split_at:]

    def get_batch(split, batch_size, block_size):
        source = train_data if split == "train" else val_data
        starts = rng.integers(0, len(source) - block_size - 1, size=batch_size)
        x = np.stack([source[s:s + block_size] for s in starts])
        y = np.stack([source[s + 1:s + block_size + 1] for s in starts])
        return mx.array(x), mx.array(y)

    x_demo, y_demo = get_batch("train", 4, 16)
    assert decode(x_demo[0]) == "\nLet them accuse"

    class CausalSelfAttention(nn.Module):
        def __init__(self, d_model, n_heads, block_size):
            super().__init__()
            self.n_heads, self.d_head = n_heads, d_model // n_heads
            self.W_Q = nn.Linear(d_model, d_model, bias=False)
            self.W_K = nn.Linear(d_model, d_model, bias=False)
            self.W_V = nn.Linear(d_model, d_model, bias=False)
            self.W_O = nn.Linear(d_model, d_model, bias=False)
            self._mask = mx.tril(mx.ones((block_size, block_size), dtype=mx.bool_))

        def __call__(self, x):
            B, T, d = x.shape
            q = self.W_Q(x).reshape(B, T, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
            k = self.W_K(x).reshape(B, T, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
            v = self.W_V(x).reshape(B, T, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
            scores = q @ k.transpose(0, 1, 3, 2) / math.sqrt(self.d_head)
            scores = mx.where(self._mask[:T, :T], scores, -mx.inf)
            out = (mx.softmax(scores, axis=-1) @ v).transpose(0, 2, 1, 3).reshape(B, T, d)
            return self.W_O(out)

    class MLP(nn.Module):
        def __init__(self, d_model):
            super().__init__()
            self.fc1 = nn.Linear(d_model, 4 * d_model)
            self.fc2 = nn.Linear(4 * d_model, d_model)

        def __call__(self, x):
            return self.fc2(nn.gelu(self.fc1(x)))

    class Block(nn.Module):
        def __init__(self, d_model, n_heads, block_size):
            super().__init__()
            self.ln1 = nn.LayerNorm(d_model)
            self.attention = CausalSelfAttention(d_model, n_heads, block_size)
            self.ln2 = nn.LayerNorm(d_model)
            self.mlp = MLP(d_model)

        def __call__(self, x):
            x = x + self.attention(self.ln1(x))
            return x + self.mlp(self.ln2(x))

    class GPT(nn.Module):
        def __init__(self, vocab_size, d_model, n_heads, n_layers, block_size):
            super().__init__()
            self.block_size = block_size
            self.token_embedding = nn.Embedding(vocab_size, d_model)
            self.position_embedding = nn.Embedding(block_size, d_model)
            self.blocks = [Block(d_model, n_heads, block_size) for _ in range(n_layers)]
            self.ln_final = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab_size)

        def __call__(self, tokens):
            B, T = tokens.shape
            x = self.token_embedding(tokens) + self.position_embedding(mx.arange(T))
            for block in self.blocks:
                x = block(x)
            return self.head(self.ln_final(x))

        def generate(self, tokens, max_new_tokens, temperature=1.0):
            for _ in range(max_new_tokens):
                logits = self(tokens[:, -self.block_size:])[:, -1, :] / temperature
                tokens = mx.concatenate([tokens, mx.random.categorical(logits)[:, None]], axis=1)
                mx.eval(tokens)
            return tokens

    class NaiveTiedGPT(GPT):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.head.weight = self.token_embedding.weight

    class TiedGPT(GPT):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            del self.head

        def __call__(self, tokens):
            B, T = tokens.shape
            x = self.token_embedding(tokens) + self.position_embedding(mx.arange(T))
            for block in self.blocks:
                x = block(x)
            return self.token_embedding.as_linear(self.ln_final(x))

    count = lambda m: sum(p.size for _, p in tree_flatten(m.parameters()))
    CONFIG = dict(vocab_size=vocab_size, d_model=128, n_heads=4, n_layers=4, block_size=128)
    model = GPT(**CONFIG)
    mx.eval(model.parameters())
    assert count(model) == 824_385
    model(get_batch("train", 4, 8)[0])

    # 4.3 / 4.4: the hand-written attention against numpy and nn.MultiHeadAttention
    def softmax_rows(z):
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=-1, keepdims=True)

    attn = model.blocks[0].attention
    T_check = 10
    x_check = mx.random.normal((1, T_check, 128))
    out_mlx = np.array(attn(x_check))[0]
    W = {name: np.array(getattr(attn, name).weight, dtype=np.float64).T for name in ("W_Q", "W_K", "W_V", "W_O")}
    X64 = np.array(x_check, dtype=np.float64)[0]
    mask = np.tril(np.ones((T_check, T_check), dtype=bool))
    heads = []
    for hd in range(4):
        cols = slice(hd * 32, (hd + 1) * 32)
        Q, K, V = ((X64 @ W[name])[:, cols] for name in ("W_Q", "W_K", "W_V"))
        heads.append(softmax_rows(np.where(mask, Q @ K.T / np.sqrt(32), -np.inf)) @ V)
    numpy_diff = float(np.abs(out_mlx - np.concatenate(heads, axis=1) @ W["W_O"]).max())
    mha = nn.MultiHeadAttention(128, 4, bias=False)
    mha.query_proj.weight, mha.key_proj.weight = attn.W_Q.weight, attn.W_K.weight
    mha.value_proj.weight, mha.out_proj.weight = attn.W_V.weight, attn.W_O.weight
    additive = nn.MultiHeadAttention.create_additive_causal_mask(T_check)
    mha_diff = mx.abs(attn(x_check) - mha(x_check, x_check, x_check, mask=additive)).max().item()
    assert numpy_diff < 1e-6 and mha_diff < 1e-6
    additive_small = np.array(nn.MultiHeadAttention.create_additive_causal_mask(6))

    def estimate_loss(model, split, batches=40, batch_size=64):
        model.eval()
        losses = []
        for _ in range(batches):
            x, y = get_batch(split, batch_size, model.block_size)
            losses.append(nn.losses.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1),
                                                  reduction="mean").item())
        model.train()
        return float(np.mean(losses))

    estimate_loss(model, "val")
    bigram_loss = bigram_baseline(train_data, val_data, vocab_size)
    assert f"{bigram_loss:.3f}" == "2.482"

    def train_model(model, steps, batch_size=64, lr=1e-3, eval_every=250):
        optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.01)

        def loss_fn(model, x, y):
            return nn.losses.cross_entropy(model(x).reshape(-1, vocab_size), y.reshape(-1), reduction="mean")

        loss_and_grad = nn.value_and_grad(model, loss_fn)
        state = [model.state, optimizer.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def step(x, y):
            loss, grads = loss_and_grad(model, x, y)
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            optimizer.update(model, grads)
            return loss

        history = {"step": [], "train": [], "val": []}
        model.train()
        for s in range(1, steps + 1):
            step(*get_batch("train", batch_size, model.block_size))
            mx.eval(state)
            if s % eval_every == 0 or s == steps:
                history["step"].append(s)
                history["train"].append(estimate_loss(model, "train"))
                history["val"].append(estimate_loss(model, "val"))
        return history

    mx.random.seed(0)
    model = GPT(**CONFIG)
    mx.eval(model.parameters())
    start = time.time()
    history = train_model(model, 3000)
    print(f"  MLX GPT trained in {time.time() - start:.0f} s, val loss {history['val'][-1]:.3f} (notebook 1.585)")
    assert close(history["val"][-1], 1.585, 0.04) and close(history["val"][0], 2.418, 0.08)

    prompt = mx.array(encode("ROMEO:\n"))[None, :]
    samples = {}
    for temperature in (0.5, 1.0):
        mx.random.seed(1)
        samples[temperature] = decode(model.generate(prompt, 300, temperature)[0])

    # solution 3 (consumes the batch stream exactly as the notebook does), then solution 4: weight tying
    mx.random.seed(0)
    cheater = GPT(vocab_size=vocab_size, d_model=64, n_heads=2, n_layers=2, block_size=64)
    for block in cheater.blocks:
        block.attention._mask = mx.ones((64, 64), dtype=mx.bool_)
    mx.eval(cheater.parameters())
    optimizer = optim.AdamW(learning_rate=1e-3)
    loss_and_grad = nn.value_and_grad(cheater, lambda m, x, y: nn.losses.cross_entropy(
        m(x).reshape(-1, vocab_size), y.reshape(-1), reduction="mean"))
    for _ in range(400):
        _, grads = loss_and_grad(cheater, *get_batch("train", 64, 64))
        optimizer.update(cheater, grads)
        mx.eval(cheater.parameters(), optimizer.state)
    get_batch("val", 64, 64)

    small = dict(vocab_size=vocab_size, d_model=64, n_heads=2, n_layers=2, block_size=64)
    tying = {}
    for name, cls in (("untied", GPT), ("naive 'tied'", NaiveTiedGPT), ("tied", TiedGPT)):
        mx.random.seed(0)
        m = cls(**small)
        mx.eval(m.parameters())
        h = train_model(m, 1500)
        tying[name] = (count(m), h["val"][-1])
    assert tying["untied"][0] == tying["naive 'tied'"][0] == 112_065 and tying["tied"][0] == 107_840
    assert all(close(tying[k][1], v, 0.05) for k, v in (("untied", 1.735), ("naive 'tied'", 1.736), ("tied", 1.740)))
    return dict(numpy_diff=numpy_diff, mha_diff=mha_diff, additive_small=additive_small, bigram_loss=bigram_loss,
                history=history, samples=samples, tying=tying)


# ================================================================ MLX 03: sheet
def sheet_mlx_03():
    r = cached("mlx_03", compute_mlx_03)
    t = cached("pytorch_03", compute_pytorch_03)
    h, ht = r["history"], t["history"]
    uniform = math.log(65)

    fig = new_figure("The same GPT in MLX: additive masks, compiled steps, parameters as values",
                     r"softmax(where(mask, S, $-\infty$)) = softmax(S + mask);  "
                     "compiled step: value_and_grad → clip_grad_norm → AdamW;  "
                     "sample: mx.random.categorical(logits / τ)")
    gs = grid(fig, top=0.80, wspace=0.34, hspace=0.45)

    sub = gs[0, 0].subgridspec(1, 2, wspace=0.18)
    T = 6
    allowed = np.tril(np.ones((T, T)))
    ax = fig.add_subplot(sub[0, 0])
    heat(ax, allowed, list(range(T)), list(range(T)), "", "query", "key",
         labels=[["1" if v else "0" for v in row] for row in allowed], vmax=1.6, fontsize=10)
    ax.text(T / 2, T + 0.45, "boolean, mx.where", ha="center", va="top", fontsize=10.5, color=INK2)
    ax = fig.add_subplot(sub[0, 1])
    add = r["additive_small"]
    assert np.array_equal(add < -1e30, allowed == 0) and np.all(add[allowed == 1] == 0)
    heat(ax, allowed, list(range(T)), list(range(T)), "", "", "key",
         labels=[["0" if v else "−∞" for v in row] for row in allowed], vmax=1.6, fontsize=9.5)
    ax.text(T / 2, T + 0.45, "additive, nn.MultiHeadAttention", ha="center", va="top", fontsize=10.5, color=INK2)
    cell_title(fig, gs[0, 0], "Two ways to write the causal mask", dy=0.065)

    ax = fig.add_subplot(gs[0, 1])
    checks = [("MLX vs numpy\n(nb 10)", r["numpy_diff"], AQUA), ("MLX vs nn.Multi-\nHeadAttention", r["mha_diff"], AQUA)]
    ax.bar(range(2), [c[1] for c in checks], width=0.55, color=[c[2] for c in checks], zorder=2)
    for k, (_, v, _) in enumerate(checks):
        ax.text(k, v * 1.3, f"{v:.1e}", ha="center", fontsize=10)
    ax.axhline(np.finfo(np.float32).eps, color=ORANGE, linestyle="--", linewidth=1.5)
    ax.text(2.15, np.finfo(np.float32).eps * 1.3, "float32\nepsilon", ha="right", va="bottom", fontsize=9.5,
            color=ORANGE)
    ax.set_yscale("log")
    ax.set_ylim(1e-9, 1e-5)
    ax.set_xlim(-0.6, 2.2)
    ax.set_xticks(range(2), [c[0] for c in checks], fontsize=10)
    ax.set_ylabel("max |difference| (10 positions, d = 128)")
    ax.grid(axis="y", zorder=0)
    ax.set_title("The hand-written attention, cross-checked")

    ax = fig.add_subplot(gs[0, 2])
    ax.plot(h["step"], h["val"], "o-", color=AQUA, linewidth=2, markersize=4.5, label=f"MLX val → {h['val'][-1]:.3f}")
    ax.plot(ht["step"], ht["val"], "s--", color=BLUE, linewidth=1.8, markersize=4.5,
            label=f"PyTorch val → {ht['val'][-1]:.3f}")
    ax.plot(h["step"], h["train"], "-", color=AQUA_LIGHT, linewidth=1.8, label="MLX train")
    for level, label in ((uniform, f"uniform {uniform:.2f}"), (r["bigram_loss"], f"bigram {r['bigram_loss']:.2f}")):
        ax.axhline(level, color=MUTED, linestyle=":", linewidth=1.6)
        ax.text(3000, level + 0.06, label, ha="right", fontsize=9.5, color=INK2)
    ax.set_ylim(1.0, 4.5)
    ax.set_xlabel("training step (64 windows × 128 chars)")
    ax.set_ylabel("cross-entropy (nats per character)")
    ax.grid(True)
    ax.legend(loc="center right", fontsize=9.5, bbox_to_anchor=(1.0, 0.7))
    ax.set_title("3,000 steps in both frameworks")

    ax = fig.add_subplot(gs[1, 0])
    names = list(r["tying"].keys())
    values = [r["tying"][n][1] for n in names]
    colors = [AQUA, ORANGE, BLUE]
    ax.bar(range(3), values, width=0.55, color=colors, zorder=2)
    for k, n in enumerate(names):
        ax.text(k, values[k] + 0.01, f"{values[k]:.3f}\n{r['tying'][n][0]:,} p.", ha="center", va="bottom",
                fontsize=10)
    ax.set_ylim(1.6, 1.82)
    ax.set_xticks(range(3), ["untied", "head.weight =\nemb.weight", "as_linear\n(truly tied)"], fontsize=10)
    ax.set_ylabel("val loss, 1,500 steps, d = 64 (axis from 1.6)")
    ax.grid(axis="y", zorder=0)
    ax.set_title("Assigning a parameter copies a value", fontsize=12.5)

    panel(fig.add_subplot(gs[1, 1]), "The training step, compiled", [
        "`state = [model.state, optimizer.state]`",
        "`@partial(mx.compile, inputs=state,`",
        "`         outputs=state)`",
        "`def step(x, y):`",
        "`    loss, g = loss_and_grad(model, x, y)`",
        "`    g, _ = optim.clip_grad_norm(g, 1.0)`",
        "`    optimizer.update(model, g)`",
        "`    return loss`",
        "clip_grad_norm returns the clipped tree;",
        "PyTorch clips .grad in place.",
    ], fontsize=12, spacing=0.081)

    panel(fig.add_subplot(gs[1, 2]), "mx.random.categorical at τ = 0.5", [
        f"`{line}`" for line in sample_lines(r["samples"][0.5], 9)
    ], fontsize=11.5, spacing=0.083)
    save_mlx(fig, name="03_language_model.png")


SHEETS = {
    "pytorch_01": sheet_pytorch_01,
    "pytorch_02": sheet_pytorch_02,
    "pytorch_03": sheet_pytorch_03,
    "mlx_01": sheet_mlx_01,
    "mlx_02": sheet_mlx_02,
    "mlx_03": sheet_mlx_03,
}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Draw the concept sheets of pytorch/ and mlx/ notebooks 01-03.")
    parser.add_argument("sheets", nargs="*", metavar="SHEET",
                        help=f"sheets to draw, any of: {', '.join(SHEETS)} (default: all six)")
    selected = parser.parse_args().sheets or list(SHEETS)
    unknown = [name for name in selected if name not in SHEETS]
    if unknown:
        parser.error(f"unknown sheet(s) {', '.join(unknown)}; choose from {', '.join(SHEETS)}")
    for name in selected:
        SHEETS[name]()
