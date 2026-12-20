#!/usr/bin/env python3
"""Concept sheet for 01_gpt/02_teach_it_to_learn.ipynb.

Recomputes every number on the sheet from the notebook's datasets, seeds and hyperparameters (the
two Gaussian clouds, XOR, prerequisites notebook 08's spiral with two arms; full-batch gradient
descent on the cross-entropy of one sigmoid neuron) and checks them against the values the notebook
prints. The worked examples are checked exactly; trained quantities are checked within a small
tolerance, since BLAS differences between numpy versions can move the last digits. The values are
the NOTEBOOK constants below, copied into this script because committed notebooks carry no
outputs: update them when the notebook's printed numbers change.

Writes 01_gpt/img/02_teach_it_to_learn.png. numpy and matplotlib only; runs in a few seconds.

Run from anywhere:  python scripts/make_gpt_02_concept_images.py
"""
import math

import numpy as np

from viz_style import (REPO, INK, INK2, MUTED, BLUE, BLUE_LIGHT, ORANGE, AQUA, GRID, new_figure, grid, panel)
from viz_style import save as _save

GPT = REPO / "01_gpt"

# Values printed by the notebook (Anaconda, numpy 1.26, CPU).
NOTEBOOK = {
    "ex1_loss_w03": 0.525, "ex1_loss_w04": 0.470,
    "ex2_loss_before": 0.9741, "ex2_loss_after": 0.0386,
    "clouds_start_loss": 0.7077, "clouds_start_acc": 0.55,
    "clouds_loss_2000": 0.1158, "clouds_acc_2000": 0.98, "clouds_best_line": 0.985,
    "clouds_loss_min": 0.115794,
    "safe_rate": 1.86, "local_rate": 26.46,
    "xor_loss": math.log(2), "xor_best_line": 0.75,
    "spiral_loss": 0.3990, "spiral_acc": 0.695, "spiral_best_line": 0.82,
}
TOLERANCE = {"loss": 2e-3, "acc": 0.011, "rate": 0.05}


def close(name, value, kind):
    expected = NOTEBOOK[name]
    tolerance = TOLERANCE[kind] * (expected if kind == "rate" else 1.0)
    assert abs(value - expected) <= tolerance, f"{name}: computed {value:.6f}, notebook {expected:.6f}"


# ================================================================ the notebook's functions
def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def predict_proba(w, b, X):
    return sigmoid(X @ w + b)


def cross_entropy(w, b, X, y):
    p = np.clip(predict_proba(w, b, X), 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def accuracy(w, b, X, y):
    return np.mean((X @ w + b > 0).astype(float) == y)


def gradient(w, b, X, y):
    error = predict_proba(w, b, X) - y
    return X.T @ error / len(y), error.mean()


def train(w, b, X, y, learning_rate, steps, snapshot_steps=()):
    w = w.copy()
    losses = [cross_entropy(w, b, X, y)]
    snapshots = {0: (w.copy(), b)}
    for step in range(1, steps + 1):
        grad_w, grad_b = gradient(w, b, X, y)
        w = w - learning_rate * grad_w
        b = b - learning_rate * grad_b
        losses.append(cross_entropy(w, b, X, y))
        if step in snapshot_steps:
            snapshots[step] = (w.copy(), b)
    snapshots[steps] = (w.copy(), b)
    return w, b, np.array(losses), snapshots


def make_two_clouds(points_per_class=100, seed=42):
    r = np.random.default_rng(seed)
    class_0 = r.normal(size=(points_per_class, 2)) * 0.8 + np.array([0.0, 0.0])
    class_1 = r.normal(size=(points_per_class, 2)) * 0.8 + np.array([2.0, 1.5])
    X = np.vstack([class_0, class_1])
    y = np.concatenate([np.zeros(points_per_class), np.ones(points_per_class)])
    order = r.permutation(len(y))
    return X[order], y[order]


def make_spiral(points_per_class=100, n_classes=2, noise=0.2, seed=42):
    r = np.random.default_rng(seed)
    X = np.zeros((points_per_class * n_classes, 2))
    y = np.zeros(points_per_class * n_classes)
    for k in range(n_classes):
        idx = range(points_per_class * k, points_per_class * (k + 1))
        radius = np.linspace(0.0, 1.0, points_per_class)
        angle = np.linspace(k * 4, (k + 1) * 4, points_per_class) + r.normal(scale=noise, size=points_per_class)
        X[idx] = np.c_[radius * np.sin(angle), radius * np.cos(angle)]
        y[idx] = k
    return X, y


def best_line_accuracy(X, y, n_angles=720):
    best = 0.0
    for angle in np.linspace(0, np.pi, n_angles, endpoint=False):
        normal = np.array([np.cos(angle), np.sin(angle)])
        projections = X @ normal
        thresholds = np.r_[np.sort(projections) - 1e-9, projections.max() + 1.0]
        for threshold in thresholds:
            above = (projections > threshold).astype(float)
            best = max(best, np.mean(above == y), np.mean((1 - above) == y))
    return best


def hessian(w, b, X_tilde):
    p = predict_proba(w, b, X_tilde[:, :-1])
    return X_tilde.T @ (X_tilde * (p * (1 - p))[:, None]) / len(X_tilde)


# ================================================================ compute
def compute():
    r = {}
    # Example 1
    x_line = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y_line = np.array([0.0, 0.0, 1.0, 1.0])
    r["ex1_w"] = np.linspace(-1, 1, 801)
    r["ex1_loss"] = np.array([cross_entropy(np.array([v]), 0.5, x_line, y_line) for v in r["ex1_w"]])
    r["ex1_acc"] = np.array([accuracy(np.array([v]), 0.5, x_line, y_line) for v in r["ex1_w"]])
    close("ex1_loss_w03", cross_entropy(np.array([0.3]), 0.5, x_line, y_line), "loss")
    close("ex1_loss_w04", cross_entropy(np.array([0.4]), 0.5, x_line, y_line), "loss")
    assert accuracy(np.array([0.3]), 0.5, x_line, y_line) == accuracy(np.array([0.4]), 0.5, x_line, y_line) == 0.75

    # Example 2
    x_one, y_one = np.array([[1.0, 2.0]]), np.array([1.0])
    w, b = np.array([0.5, -0.5]), 0.0
    close("ex2_loss_before", cross_entropy(w, b, x_one, y_one), "loss")
    grad_w, grad_b = gradient(w, b, x_one, y_one)
    close("ex2_loss_after", cross_entropy(w - grad_w, b - grad_b, x_one, y_one), "loss")

    # the two clouds
    X, y = make_two_clouds()
    w_start, b_start = np.array([-0.5, 1.0]), 0.5
    close("clouds_start_loss", cross_entropy(w_start, b_start, X, y), "loss")
    close("clouds_start_acc", accuracy(w_start, b_start, X, y), "acc")
    w_t, b_t, losses, snapshots = train(w_start, b_start, X, y, 1.0, 2000, snapshot_steps=(5, 20, 100))
    close("clouds_loss_2000", losses[-1], "loss")
    close("clouds_acc_2000", accuracy(w_t, b_t, X, y), "acc")
    r["clouds_best_line"] = best_line_accuracy(X, y)
    close("clouds_best_line", r["clouds_best_line"], "acc")
    r.update(X=X, y=y, snapshots=snapshots, clouds_losses=losses,
             snapshot_acc={s: accuracy(sw, sb, X, y) for s, (sw, sb) in snapshots.items()})

    # learning-rate bounds and runs
    X_tilde = np.c_[X, np.ones(len(y))]
    r["safe_rate"] = 8.0 / np.linalg.eigvalsh(X_tilde.T @ X_tilde / len(y)).max()
    theta = np.r_[w_t, b_t]
    for _ in range(5):
        g_w, g_b = gradient(theta[:2], theta[2], X, y)
        theta = theta - np.linalg.solve(hessian(theta[:2], theta[2], X_tilde), np.r_[g_w, g_b])
    r["loss_min"] = cross_entropy(theta[:2], theta[2], X, y)
    r["local_rate"] = 2.0 / np.linalg.eigvalsh(hessian(theta[:2], theta[2], X_tilde)).max()
    close("clouds_loss_min", r["loss_min"], "loss")
    close("safe_rate", r["safe_rate"], "rate")
    close("local_rate", r["local_rate"], "rate")
    r["rates"] = [0.1, 1.0, 10.0, 25.0, 30.0]
    r["rate_losses"] = {rate: train(w_start, b_start, X, y, rate, 1000)[2] for rate in r["rates"]}

    # XOR
    X_xor = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y_xor = np.array([0.0, 1.0, 1.0, 0.0])
    r["xor_runs"] = []
    for seed in range(5):
        g = np.random.default_rng(seed)
        _, _, xor_losses, _ = train(g.normal(size=2), g.normal(), X_xor, y_xor, 1.0, 5000)
        close("xor_loss", xor_losses[-1], "loss")
        r["xor_runs"].append(xor_losses)
    close("xor_best_line", best_line_accuracy(X_xor, y_xor), "acc")

    # spiral
    X_s, y_s = make_spiral()
    w_s, b_s, spiral_losses, _ = train(np.zeros(2), 0.0, X_s, y_s, 1.0, 20000)
    close("spiral_loss", spiral_losses[-1], "loss")
    close("spiral_acc", accuracy(w_s, b_s, X_s, y_s), "acc")
    close("spiral_loss", spiral_losses[1000], "loss")
    r["spiral_best_line"] = best_line_accuracy(X_s, y_s)
    close("spiral_best_line", r["spiral_best_line"], "acc")
    r.update(spiral_losses=spiral_losses, spiral_acc=accuracy(w_s, b_s, X_s, y_s))
    return r


# ================================================================ sheet
def sheet():
    r = compute()
    fig = new_figure("Teach it to learn",
                     "One sigmoid neuron finds its own weights: cross-entropy, its gradient (p − y)x, "
                     "gradient descent, and the wall a single line cannot pass")
    gs = grid(fig)

    # [0,0] formulas
    panel(fig.add_subplot(gs[0, 0]), "Loss, gradient, step", [
        r"neuron:  $p = \sigma(\mathbf{w}\cdot\mathbf{x} + b)$",
        r"loss:  $\ell = -[\,y\,\log p + (1-y)\log(1-p)\,]$",
        r"smooth, convex, punishes confident mistakes",
        "",
        r"chain rule: $\sigma'(z) = p(1-p)$ cancels",
        r"$\nabla_{\mathbf{w}}\ell = (p - y)\,\mathbf{x}$,   $\partial\ell/\partial b = p - y$",
        "",
        r"step:  $\mathbf{w} \leftarrow \mathbf{w} - \eta\,\frac{1}{N}X^\top(\mathbf{p} - \mathbf{y})$",
        r"perceptron: same form, hard $\hat y$, updates on mistakes only",
        "",
        r"finite differences agree to ~$10^{-11}$",
    ], fontsize=11.5, spacing=0.08)

    # [0,1] staircase vs slope
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(r["ex1_w"], r["ex1_loss"], color=BLUE, linewidth=2.5, label="cross-entropy")
    ax.set_xlabel("w  (4 points on a line, b = 0.5)")
    ax.set_ylabel("cross-entropy", color=BLUE)
    ax.grid(True)
    twin = ax.twinx()
    twin.plot(r["ex1_w"], r["ex1_acc"], color=ORANGE, linewidth=2.2, drawstyle="steps-mid", label="accuracy")
    twin.set_ylim(-0.03, 1.08)
    twin.set_ylabel("accuracy", color=ORANGE)
    twin.spines["right"].set_visible(True)
    ax.set_title("Accuracy is a staircase, loss a slope")
    lines = ax.get_lines() + twin.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], loc="upper center", fontsize=9.5)

    # [0,2] boundary moving
    ax = fig.add_subplot(gs[0, 2])
    X, y = r["X"], r["y"]
    ax.scatter(X[y == 0, 0], X[y == 0, 1], s=9, color=BLUE_LIGHT, edgecolor=BLUE, linewidths=0.4)
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=9, color="#f6c1ab", edgecolor=ORANGE, linewidths=0.4)
    shades = ["#c9c8c2", "#a9a8a2", "#7f7e79", "#4d4c49", INK]
    x1 = np.linspace(-3, 5, 2)
    for color, (step, (w_snap, b_snap)) in zip(shades, sorted(r["snapshots"].items())):
        ax.plot(x1, -(w_snap[0] * x1 + b_snap) / w_snap[1], color=color, linewidth=2,
                label=f"step {step}: {r['snapshot_acc'][step]:.0%}")
    ax.set_xlim(-3, 5)
    ax.set_ylim(-3, 7.5)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title("The boundary rotates, then slides")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.5, handlelength=1.5, frameon=True, facecolor="white",
              edgecolor=GRID, title="boundary at step: accuracy", title_fontsize=8.5)

    # [1,0] learning rates
    ax = fig.add_subplot(gs[1, 0])
    colors = [MUTED, BLUE_LIGHT, BLUE, AQUA, ORANGE]
    for color, rate in zip(colors, r["rates"]):
        ax.plot(np.maximum(r["rate_losses"][rate] - r["loss_min"], 1e-16), color=color, linewidth=1.8,
                label=f"η = {rate:g}")
    ax.axhspan(1e-17, 1e-14, color=GRID, alpha=0.8)
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 3)
    ax.set_xlabel("step")
    ax.set_ylabel("loss − minimum")
    ax.set_title(f"Learning rate: converges below 2/h_max ≈ {r['local_rate']:.0f}")
    ax.grid(True)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.6), fontsize=8.5, ncol=1)

    # [1,1] the wall
    ax = fig.add_subplot(gs[1, 1])
    steps = np.arange(1, len(r["spiral_losses"]) + 1)
    ax.plot(steps[:len(r["clouds_losses"])], r["clouds_losses"], color=BLUE, linewidth=2.2, label="two clouds")
    for k, run in enumerate(r["xor_runs"]):
        ax.plot(steps[:len(run)], run, color=ORANGE, linewidth=1.2, label="XOR, 5 starts" if k == 0 else None)
    ax.plot(steps, r["spiral_losses"], color=AQUA, linewidth=2.2, label="spiral")
    ax.axhline(math.log(2), color=MUTED, linestyle="--", linewidth=1.2, label="ln 2: knows nothing")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("step + 1 (log scale)")
    ax.set_ylabel("cross-entropy")
    ax.set_title("The wall: XOR and the spiral hit a floor")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=8.5)

    # [1,2] numbers
    curves = r["clouds_losses"]
    panel(fig.add_subplot(gs[1, 2]), "What the numbers say", [
        f"two clouds: loss {curves[0]:.3f} → {curves[-1]:.3f},  accuracy 55% → 98%",
        f"best any line can do there: {r['clouds_best_line']:.1%}",
        f"perceptron: never settles on overlapping data",
        "",
        f"η < 8/λ_max = {r['safe_rate']:.2f}: every step lowers the loss",
        f"η < 2/h_max = {r['local_rate']:.1f}: converges; above it, never settles",
        "",
        r"XOR: 4 inequalities contradict → no line works",
        r"best loss on XOR: exactly ln 2, with p = 0.5 everywhere",
        f"spiral: loss {r['spiral_losses'][-1]:.2f}, accuracy {r['spiral_acc']:.0%}, same at 1k and 20k steps",
        f"best line {r['spiral_best_line']:.0%}: the model is the limit, not the training",
    ], fontsize=10.5, spacing=0.077)

    _save(fig, folder=GPT / "img", name="02_teach_it_to_learn.png")


if __name__ == "__main__":
    sheet()
