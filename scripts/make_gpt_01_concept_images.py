#!/usr/bin/env python3
"""Concept sheet for 01_gpt/01_one_neuron.ipynb.

Recomputes every number on the sheet from the notebook's weights, data and seeds (Example 2, the
logic gates, the fruit data of section 4.4, the grid search of 4.5, the random-guess experiment of
4.6 and the threshold-function counts of Solution 6) and checks them against the values the
notebook prints. Everything is CPU numpy with fixed seeds, so the checks are exact up to the
printed rounding (the guess experiment gets a small tolerance, in case a BLAS changes a tie).
The values are the NOTEBOOK constants below, copied into this script because committed notebooks
carry no outputs: update them when the notebook's printed numbers change.

Writes 01_gpt/img/01_one_neuron.png. Runs in a few seconds.

Run from anywhere:  python scripts/make_gpt_01_concept_images.py
"""
import itertools

import numpy as np

from viz_style import (REPO, INK, INK2, MUTED, BLUE, BLUE_LIGHT, ORANGE, AQUA, CARD, SEQ,
                       new_figure, grid, panel)
from viz_style import save as _save

GPT = REPO / "01_gpt"

# Values printed by the notebook (CPU, fixed seeds).
NOTEBOOK = {
    "norm_w": 2.236, "distance_origin": 1.789, "sigma_A": 0.98201, "sigma_B": 0.26894,
    "sigma_A_x3": 0.999994, "sigma_B_x3": 0.047426,
    "accuracy_fruit": 0.965, "accuracy_means": 0.960, "n_wrong": 7,
    "grid_lines": 144_360, "grid_best": {"AND": 4, "OR": 4, "NAND": 4, "XOR": 3},
    "grid_fraction": {"AND": 0.023, "OR": 0.024, "NAND": 0.023, "XOR": 0.094},
    "guess_best": {2: 0.940, 100: 0.693, 1000: 0.583},
    "guess_hidden": {2: 0.935, 100: 0.946, 1000: 0.936},
    "threshold_functions": {2: 14, 3: 104, 4: 1882},
}
GUESS_TOLERANCE = 0.01


def step(z):
    return (np.asarray(z) > 0).astype(int)


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


# ================================================================ compute
def compute():
    r = {}
    # Example 2 and 3
    w_ex, b_ex = np.array([2.0, 1.0]), -4.0
    A, B = np.array([3.0, 2.0]), np.array([1.0, 1.0])
    r["norm_w"] = np.linalg.norm(w_ex)
    r["distance_origin"] = abs(b_ex) / r["norm_w"]
    r["sigma_A"], r["sigma_B"] = float(sigmoid(A @ w_ex + b_ex)), float(sigmoid(B @ w_ex + b_ex))
    r["sigma_A_x3"], r["sigma_B_x3"] = float(sigmoid(3 * (A @ w_ex + b_ex))), float(sigmoid(3 * (B @ w_ex + b_ex)))

    # gates
    gate_inputs = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    gates = {"AND": (np.array([1.0, 1.0]), -1.5), "OR": (np.array([1.0, 1.0]), -0.5),
             "NAND": (np.array([-1.0, -1.0]), 1.5)}
    targets = {"AND": np.array([0, 0, 0, 1]), "OR": np.array([0, 1, 1, 1]),
               "NAND": np.array([1, 1, 1, 0]), "XOR": np.array([0, 1, 1, 0])}
    for name, (w, b) in gates.items():
        assert np.array_equal(step(gate_inputs @ w + b), targets[name]), name

    # fruit data (section 4.4)
    fruit_rng = np.random.default_rng(42)
    unripe = fruit_rng.normal(loc=[1.0, 1.0], scale=0.7, size=(100, 2))
    ripe = fruit_rng.normal(loc=[2.6, 2.4], scale=0.7, size=(100, 2))
    X = np.vstack([unripe, ripe])
    y = np.concatenate([np.zeros(100, dtype=int), np.ones(100, dtype=int)])
    w_fruit, b_fruit = np.array([1.0, 1.0]), -3.5
    predictions = step(X @ w_fruit + b_fruit)
    r["accuracy_fruit"] = (predictions == y).mean()
    r["n_wrong"] = int((predictions != y).sum())
    m0, m1 = unripe.mean(0), ripe.mean(0)
    w_means = m1 - m0
    r["accuracy_means"] = (step(X @ w_means - w_means @ (m0 + m1) / 2) == y).mean()
    r["fruit"] = (unripe, ripe, predictions != y)

    # grid search (section 4.5)
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    offsets = np.linspace(-2, 2, 401)
    directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    z_grid = (gate_inputs @ directions.T)[:, :, None] + offsets[None, None, :]
    r["grid_lines"] = len(angles) * len(offsets)
    r["grid_best"], r["grid_fraction"], correct = {}, {}, {}
    for name, target in targets.items():
        c = (step(z_grid) == target[:, None, None]).sum(axis=0)
        correct[name] = c
        r["grid_best"][name] = int(c.max())
        r["grid_fraction"][name] = (c == c.max()).mean()
    margin = np.where(correct["XOR"] == 3, np.abs(z_grid).min(axis=0), -1.0)
    i, j = np.unravel_index(np.argmax(margin), margin.shape)
    r["lines"] = dict(gates, XOR=(directions[i], offsets[j]))
    r["targets"], r["gate_inputs"] = targets, gate_inputs

    # random guesses (section 4.6)
    r["dims"] = [2, 5, 10, 20, 50, 100, 200, 500, 1000]
    r["guess_best"], r["guess_hidden"] = {}, {}
    for d in r["dims"]:
        g = np.random.default_rng(0)
        u = g.normal(size=d)
        u /= np.linalg.norm(u)
        labels = g.integers(0, 2, size=1000)
        Xd = g.normal(size=(1000, d)) + 1.5 * (2 * labels - 1)[:, None] * u
        W = g.normal(size=(d, 2000))
        W /= np.linalg.norm(W, axis=0)
        r["guess_best"][d] = (step(Xd @ W) == labels[:, None]).mean(axis=0).max()
        r["guess_hidden"][d] = (step(Xd @ u) == labels).mean()

    # threshold functions (Solution 6)
    r["threshold_functions"] = {}
    for n in (2, 3, 4):
        corners = np.array(list(itertools.product([0, 1], repeat=n)))
        weights = np.array(list(itertools.product(range(-3, 4), repeat=n)))
        biases = np.arange(-3 * n - 0.5, 3 * n + 1, 1.0)
        z = (corners @ weights.T)[:, :, None] + biases[None, None, :]
        codes = step(z).reshape(len(corners), -1).T @ (2 ** np.arange(len(corners)))
        r["threshold_functions"][n] = len(np.unique(codes))
    return r


def check(r):
    for key in ["norm_w", "distance_origin", "accuracy_fruit", "accuracy_means"]:
        assert abs(r[key] - NOTEBOOK[key]) < 6e-4, (key, r[key])
    for key in ["sigma_A", "sigma_B", "sigma_A_x3", "sigma_B_x3"]:
        assert abs(r[key] - NOTEBOOK[key]) < 6e-6, (key, r[key])
    assert r["n_wrong"] == NOTEBOOK["n_wrong"] and r["grid_lines"] == NOTEBOOK["grid_lines"]
    assert r["grid_best"] == NOTEBOOK["grid_best"]
    for name, value in NOTEBOOK["grid_fraction"].items():
        assert abs(r["grid_fraction"][name] - value) < 6e-4, name
    for d in NOTEBOOK["guess_best"]:
        assert abs(r["guess_best"][d] - NOTEBOOK["guess_best"][d]) <= GUESS_TOLERANCE, d
        assert abs(r["guess_hidden"][d] - NOTEBOOK["guess_hidden"][d]) <= GUESS_TOLERANCE, d
    assert r["threshold_functions"] == NOTEBOOK["threshold_functions"]


# ================================================================ sheet
def sheet():
    r = compute()
    check(r)
    fig = new_figure("One neuron",
                     "A weighted vote and a threshold: weights are a direction, the bias an offset, "
                     "and every weight here is chosen by hand")
    gs = grid(fig)

    # [0,0] formulas
    panel(fig.add_subplot(gs[0, 0]), "The neuron", [
        r"vote:   $z = \mathbf{w}\cdot\mathbf{x} + b$",
        r"decide:   $y = H(z)$ (step)   or   $p = \sigma(z) = 1/(1+e^{-z})$",
        "",
        r"boundary $\mathbf{w}\cdot\mathbf{x} + b = 0$: a line, plane, hyperplane",
        r"$\mathbf{w}$ is its normal and points to the yes side",
        r"signed distance $z/\|\mathbf{w}\|$; offset from origin $|b|/\|\mathbf{w}\|$",
        "",
        r"$z = \log\, p/(1-p)$: the log-odds of yes",
        r"$(\mathbf{w}, b) \to (c\mathbf{w}, cb)$, $c>0$: same line, more confident",
    ], fontsize=11.5, spacing=0.088)

    # [0,1] Example 2 geometry
    ax = fig.add_subplot(gs[0, 1])
    w_ex, b_ex = np.array([2.0, 1.0]), -4.0
    g1, g2 = np.meshgrid(np.linspace(-1, 4.5, 200), np.linspace(-1, 5, 200))
    z_plane = 2 * g1 + g2 - 4
    ax.contourf(g1, g2, sigmoid(z_plane), levels=np.linspace(0, 1, 11), cmap=SEQ, alpha=0.45)
    ax.contour(g1, g2, z_plane, levels=[-2, 2, 4], colors=MUTED, linewidths=0.8)
    ax.contour(g1, g2, z_plane, levels=[0], colors=INK, linewidths=2.2)
    foot = -b_ex * w_ex / (w_ex @ w_ex)
    ax.annotate("", xy=foot + w_ex, xytext=foot, arrowprops=dict(arrowstyle="->", lw=2.2, color=ORANGE))
    ax.text(foot[0] + w_ex[0] - 0.1, foot[1] + w_ex[1] - 0.55, r"$\mathbf{w} = (2, 1)$", color=ORANGE, fontsize=11)
    ax.plot([0, foot[0]], [0, foot[1]], "--", color=INK2, lw=1.4)
    ax.text(0.15, 0.6, f"{r['distance_origin']:.2f}", color=INK2, fontsize=10, rotation=26)
    for name, x, p in [("A", (3, 2), r["sigma_A"]), ("B", (1, 1), r["sigma_B"])]:
        ax.plot(*x, "o", color=INK, markersize=7)
        ax.text(x[0] + 0.12, x[1] + (0.15 if name == "A" else -0.45), f"{name}: σ = {p:.3f}", fontsize=10, color=INK)
    ax.set_xlim(-1, 4.5)
    ax.set_ylim(-1, 5)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_title(r"Example 2: $2x_1 + x_2 - 4$, shaded by $\sigma(z)$")
    ax.grid(True)

    # [0,2] gates, 2 x 2
    sub = gs[0, 2].subgridspec(2, 2, hspace=0.45, wspace=0.25)
    square = np.linspace(-0.4, 1.4, 120)
    s1, s2 = np.meshgrid(square, square)
    plane = np.stack([s1.ravel(), s2.ravel()], axis=1)
    for k, name in enumerate(["AND", "OR", "NAND", "XOR"]):
        ax = fig.add_subplot(sub[k // 2, k % 2])
        w, b = r["lines"][name]
        ax.contourf(s1, s2, step(plane @ w + b).reshape(s1.shape), levels=[-0.5, 0.5, 1.5],
                    colors=[CARD, BLUE_LIGHT])
        ax.contour(s1, s2, (plane @ w + b).reshape(s1.shape), levels=[0], colors=INK, linewidths=1.6)
        outputs = step(r["gate_inputs"] @ w + b)
        target = r["targets"][name]
        for corner, t, o in zip(r["gate_inputs"], target, outputs):
            ax.scatter(*corner, s=70, color=BLUE if t else MUTED, zorder=3)
            if t != o:
                ax.scatter(*corner, s=260, facecolor="none", edgecolor=ORANGE, linewidth=2.2, zorder=4)
        right = int((outputs == target).sum())
        ax.set_title(f"{name}: {right}/4", fontsize=11, color=ORANGE if right < 4 else INK)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.tick_params(labelsize=8)
        ax.set_aspect("equal")
    fig.text(0.81, 0.86, "four gates — blue dot: target 1; shaded: the neuron says 1", ha="center", fontsize=10, color=INK2)

    # [1,0] fruit
    ax = fig.add_subplot(gs[1, 0])
    unripe, ripe, wrong = r["fruit"]
    X = np.vstack([unripe, ripe])
    ax.scatter(unripe[:, 0], unripe[:, 1], s=10, color=MUTED, label="unripe")
    ax.scatter(ripe[:, 0], ripe[:, 1], s=10, color=BLUE, label="ripe")
    ax.scatter(X[wrong, 0], X[wrong, 1], s=70, facecolor="none", edgecolor=ORANGE, linewidth=1.8,
               label=f"wrong ({r['n_wrong']})")
    xs = np.array([-1, 5])
    ax.plot(xs, 3.5 - xs, color=INK, lw=2, label=r"$x_1 + x_2 = 3.5$")
    ax.set_xlim(-1, 5)
    ax.set_ylim(-1, 5)
    ax.set_aspect("equal")
    ax.set_xlabel("sweetness")
    ax.set_ylabel("softness")
    ax.set_title(f"A line picked by eye: {r['accuracy_fruit']:.1%} right")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.5, ncol=2)

    # [1,1] guessing
    ax = fig.add_subplot(gs[1, 1])
    dims = r["dims"]
    ax.semilogx(dims, [r["guess_hidden"][d] for d in dims], "s-", color=AQUA, lw=2, label="hidden direction")
    ax.semilogx(dims, [r["guess_best"][d] for d in dims], "o-", color=ORANGE, lw=2, label="best of 2,000 guesses")
    ax.axhline(0.5, color=MUTED, lw=1, linestyle=":")
    ax.text(1.0, 0.51, "coin flip", fontsize=9, color=MUTED, transform=ax.get_yaxis_transform(), ha="right")
    ax.set_ylim(0.4, 1.0)
    ax.set_xlabel("number of inputs n")
    ax.set_ylabel("accuracy (axis from 0.4)")
    ax.set_title("Guessing weights fails in many dimensions")
    ax.grid(True, which="both")
    ax.legend(loc="lower left", fontsize=9.5)

    # [1,2] numbers
    t = r["threshold_functions"]
    panel(fig.add_subplot(gs[1, 2]), "What the numbers say", [
        r"AND $(1,1), -1.5$   OR $(1,1), -0.5$   NAND $(-1,-1), 1.5$",
        f"{r['grid_lines']:,} lines tried: AND, OR, NAND 4/4",
        r"XOR at most 3/4 — the diagonals $(0,1),(1,0)$ and",
        r"$(0,0),(1,1)$ cross: no line separates them",
        "",
        "Boolean functions one neuron computes, n = 2, 3, 4:",
        f"{t[2]}/16,  {t[3]}/256,  {t[4]:,}/65,536",
        "",
        f"eyeballed fruit line {r['accuracy_fruit']:.1%};  class-means line {r['accuracy_means']:.1%}",
        f"best random guess: {r['guess_best'][2]:.2f} at n = 2,  {r['guess_best'][1000]:.2f} at n = 1000",
        r"→ the weights must come from the data: notebook 02",
    ], fontsize=10.5, spacing=0.075)

    _save(fig, folder=GPT / "img", name="01_one_neuron.png")


if __name__ == "__main__":
    sheet()
