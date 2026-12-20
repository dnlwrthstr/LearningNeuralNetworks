#!/usr/bin/env python3
"""Concept sheets for prerequisites notebooks 01-05 (dot products to gradient descent).

One page per notebook that summarizes its central idea. Every number is computed here from
the same vectors, matrices, functions, learning rates and random seeds the notebook uses, and
is checked with asserts against the values the notebook prints. Those values are written into
the asserts, because committed notebooks carry no outputs: update them when a notebook's
printed numbers change.
Images are written to 00_prerequisites/img/ (01_... to 05_...; notebooks 06-10 have their own script).

Run from anywhere:  python scripts/make_prerequisites_01_05_concept_images.py
"""
from functools import partial

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Polygon

from viz_style import (REPO, SURFACE, INK, INK2, MUTED, BLUE, BLUE_LIGHT, ORANGE, AQUA, GRID, SEQ,
                       new_figure, grid, panel)
from viz_style import save as _save

LESSON = REPO / "00_prerequisites"
save = partial(_save, folder=LESSON / "img")

ORANGE_LIGHT = "#f8c9b3"
AQUA_LIGHT = "#a9e3cd"
# diverging map for signed values in [-1, 1]: blue (negative) - surface - orange (positive)
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", SURFACE, "#f2a07c", "#c4481a"])


# ================================================================ helpers
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def relu(z):
    return np.maximum(0.0, z)


def arrow(ax, start, end, color, width=2.2, zorder=4, label=None):
    ax.annotate("", xy=end, xytext=start, zorder=zorder,
                arrowprops=dict(arrowstyle="-|>", color=color, linewidth=width, mutation_scale=16,
                                shrinkA=0, shrinkB=0))
    if label is not None:
        ax.plot([], [], color=color, linewidth=width, label=label)


def plane_axes(ax, xlim, ylim, title, xlabel="x₁", ylabel="x₂"):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axhline(0, color=MUTED, linewidth=0.8, zorder=1)
    ax.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
    ax.grid(True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)


def angle_between(u, v):
    cos_theta = np.clip((u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))


# ================================================================ notebook 01
def sheet_01_vectors_and_dot_products():
    a, b = np.array([2.0, 1.0]), np.array([1.0, 3.0])
    dot = a @ b
    theta = angle_between(a, b)
    proj = dot / (b @ b) * b
    assert dot == 5.0 and round(theta, 6) == 45.0 and np.allclose(proj, [0.5, 1.5])
    assert abs((a - proj) @ b) < 1e-12
    scalar_proj = dot / np.linalg.norm(b)
    assert f"{scalar_proj:.4f}" == "1.5811"

    # Example 2 / 4.5: a neuron as a template detector
    w3, bias3 = np.array([1.0, -2.0, 0.5]), -1.0
    X3 = np.array([[2.0, 0.5, 2.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 4.0]])
    z_all = X3 @ w3 + bias3
    assert z_all.tolist() == [1.0, -3.0, 0.0, 1.0]

    # 4.6: cosine similarity of the three toy embeddings
    E = np.array([[0.9, 0.8, 0.1], [0.8, 0.9, 0.2], [0.1, 0.2, 0.9]])
    E_hat = E / np.linalg.norm(E, axis=1, keepdims=True)
    cos3 = E_hat @ E_hat.T
    assert [f"{v:.3f}" for v in (cos3[0, 1], cos3[0, 2], cos3[1, 2])] == ["0.990", "0.303", "0.389"]
    ang_cd, ang_cc = np.degrees(np.arccos(cos3[0, 1])), np.degrees(np.arccos(cos3[0, 2]))

    # 4.7: attention scores
    d = 4
    query = np.array([1.0, 0.5, -0.5, 0.0])
    keys = np.array([[1.0, 0.5, -0.5, 0.0], [0.0, 1.0, 1.0, 0.0],
                     [-1.0, -0.5, 0.5, 0.0], [2.0, 1.0, -1.0, 0.0]])
    scores = keys @ query / np.sqrt(d)
    assert np.allclose(scores, [0.75, 0.0, -0.75, 1.5]) and np.argmax(scores) == 3
    key_angles = [angle_between(k, query) for k in keys]

    # 5.3 and 5.4 use the notebook's rng(42) in order: 300 points, then the embeddings
    rng = np.random.default_rng(42)
    w2, bias2 = np.array([1.0, -1.5]), 0.5
    points = rng.uniform(-3, 3, size=(300, 2))
    z = points @ w2 + bias2
    names = ["cat", "dog", "kitten", "car", "truck", "bus"]
    animal_direction = rng.normal(size=8)
    vehicle_direction = rng.normal(size=8)
    embeddings = np.array([animal_direction + 0.5 * rng.normal(size=8) for _ in range(3)] +
                          [vehicle_direction + 0.5 * rng.normal(size=8) for _ in range(3)])
    unit = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    similarity = unit @ unit.T
    assert np.allclose(np.diag(similarity), 1.0)

    fig = new_figure("A neuron is a dot product: how far the input points along w",
                     "a·b = Σ aᵢbᵢ = ‖a‖ ‖b‖ cos θ.   A neuron computes z = w·x + b: "
                     "the weights are a template, z measures the match, z = 0 is a line ⊥ w.")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    plane_axes(ax, (-0.6, 4.6), (-0.4, 3.4), f"a·b = 5 = ‖a‖‖b‖cos θ, θ = {theta:.0f}°")
    t = np.linspace(-0.15, 1.12, 10)
    ax.plot(t * b[0], t * b[1], color=ORANGE, alpha=0.3, linewidth=1)
    arrow(ax, (0, 0), a, BLUE, label="a = (2, 1)")
    arrow(ax, (0, 0), b, ORANGE, label="b = (1, 3)")
    arrow(ax, (0, 0), proj, AQUA, width=3, zorder=5, label="proj_b a = (0.5, 1.5)")
    ax.plot([a[0], proj[0]], [a[1], proj[1]], color=INK2, linestyle="--", linewidth=1.2,
            label="leftover (1.5, −0.5) ⊥ b")
    ax.text(1.3, 1.8, f"a·b̂ = ‖a‖cos θ = {scalar_proj:.3f}", fontsize=10, color=AQUA, ha="left")
    ax.legend(loc="upper right", fontsize=9)

    ax = fig.add_subplot(gs[0, 1])
    yes = z > 0
    ax.scatter(points[yes, 0], points[yes, 1], s=14, color=ORANGE, alpha=0.75,
               label=f"z > 0: yes ({yes.sum()})", zorder=2)
    ax.scatter(points[~yes, 0], points[~yes, 1], s=14, color=BLUE, alpha=0.75,
               label=f"z ≤ 0: no ({(~yes).sum()})", zorder=2)
    xl = np.linspace(-3, 3, 50)
    ax.plot(xl, -(w2[0] * xl + bias2) / w2[1], color=INK, linewidth=2.2, label="w·x + b = 0", zorder=3)
    foot = np.array([0.0, -bias2 / w2[1]])
    arrow(ax, foot, foot + w2, INK, width=2.6, zorder=5)
    ax.text(foot[0] + w2[0] + 0.12, foot[1] + w2[1] - 0.1, "w", fontsize=13, weight="bold", zorder=5)
    plane_axes(ax, (-3, 3), (-3, 3), "One neuron w = (1, −1.5), b = 0.5")
    ax.legend(loc="lower left", fontsize=9, framealpha=1, facecolor=SURFACE, frameon=True, edgecolor="none")

    panel(fig.add_subplot(gs[0, 2]), "Two definitions, one number", [
        "Algebra: multiply matching entries, add.",
        "Geometry: ‖a‖ ‖b‖ cos θ (law of cosines).",
        "",
        "sign of a·b = sign of cos θ:",
        "  > 0 same way,  = 0 orthogonal,  < 0 opposite",
        "",
        "Neuron of Example 2: w = (1, −2, 0.5), b = −1",
        "`X @ w + b  ->  [ 1. -3.  0.  1.]`",
        "Inputs 0 and 3 match the template (z > 0);",
        "input 1 is its opposite (z = −3).",
    ], spacing=0.083)

    ax = fig.add_subplot(gs[1, 0])
    pos = np.arange(4)
    colors = [ORANGE if s == scores.max() else (BLUE if s > 0 else (MUTED if s == 0 else BLUE_LIGHT))
              for s in scores]
    ax.bar(pos, scores, width=0.6, color=colors, zorder=2)
    for p, s, ang in zip(pos, scores, key_angles):
        ax.text(p, s + (0.06 if s >= 0 else -0.06), f"{s:+.2f}", ha="center",
                va="bottom" if s >= 0 else "top", fontsize=10.5)
    ax.axhline(0, color=INK2, linewidth=1)
    ax.set_xticks(pos, [f"key {k}\n{lab}\n{ang:.0f}°" for k, (lab, ang) in
                        enumerate(zip(["= q", "⊥ q", "= −q", "= 2q"], key_angles))], fontsize=9.5)
    ax.set_ylim(-1.1, 1.9)
    ax.set_ylabel("score q·kⱼ / √d")
    ax.grid(axis="y", zorder=0)
    ax.set_title("Attention scores are dot products (d = 4)")

    ax = fig.add_subplot(gs[1, 1])
    image = ax.imshow(similarity, cmap=DIVERGING, vmin=-1, vmax=1)
    for i in range(6):
        for j in range(6):
            v = similarity[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9.5,
                    color="white" if abs(v) > 0.6 else INK)
    ax.set_xticks(range(6), names, fontsize=9.5)
    ax.set_yticks(range(6), names, fontsize=9.5)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("cosine similarity")
    cbar.outline.set_visible(False)
    ax.set_title("Toy embeddings in ℝ⁸ (seed 42): two clusters")

    panel(fig.add_subplot(gs[1, 2]), "Cosine similarity = â·b̂", [
        "Divide by both lengths: only the angle is left,",
        "a value in [−1, 1]; magnitude is ignored.",
        "",
        "cat (0.9, 0.8, 0.1), dog (0.8, 0.9, 0.2),",
        "car (0.1, 0.2, 0.9):",
        f"  cat·dog → {cos3[0, 1]:.3f}  ({ang_cd:.0f}° apart)",
        f"  cat·car → {cos3[0, 2]:.3f}  ({ang_cc:.0f}° apart)",
        "",
        "All pairs at once: E_hat @ E_hat.T,",
        "the same shape as attention's  Q Kᵀ / √d.",
    ], spacing=0.083)
    save(fig, name="01_vectors_and_dot_products.png")


# ================================================================ notebook 02
def rotation(theta_degrees):
    theta = np.radians(theta_degrees)
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


def shear(k):
    return np.array([[1.0, k], [0.0, 1.0]])


def sheet_02_matrix_multiplication():
    W = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 3.0]])
    x = np.array([1.0, 1.0, 2.0])
    y_rows = np.array([W[i] @ x for i in range(2)])
    y_cols = sum(x[j] * W[:, j] for j in range(3))
    assert y_rows.tolist() == y_cols.tolist() == (W @ x).tolist() == [3.0, 7.0]

    R, S = rotation(90), shear(1)
    SR, RS = np.round(S @ R, 10), np.round(R @ S, 10)
    assert SR.tolist() == [[1, -1], [1, 0]] and RS.tolist() == [[0, -1], [1, 1]]

    M = np.array([[1.5, 0.8], [0.3, 1.0]])
    U, sigma, Vt = np.linalg.svd(M)
    assert np.round(sigma, 4).tolist() == [1.8789, 0.6706]

    # the notebook's rng(42) sequence up to the blob of 5.3
    rng = np.random.default_rng(42)
    W_layer = rng.normal(size=(3, 4))
    b_layer = rng.normal(size=3)
    X_batch = rng.normal(size=(5, 4))
    assert (X_batch @ W_layer.T + b_layer).shape == (5, 3) and W_layer.size + b_layer.size == 15
    rng.normal(size=(256, 784))
    rng.normal(size=(512, 784))
    W1, b1 = rng.normal(size=(5, 3)), rng.normal(size=5)
    W2, b2 = rng.normal(size=(2, 5)), rng.normal(size=2)
    X_test = rng.normal(size=(10, 3))
    two_layers = (X_test @ W1.T + b1) @ W2.T + b2
    one_layer = X_test @ (W2 @ W1).T + (W2 @ b1 + b2)
    collapse_error = np.abs(two_layers - one_layer).max()
    assert collapse_error < 1e-13
    blob = rng.normal(size=(400, 2)) * 0.4

    X_xor = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y_xor = np.array([0.0, 1.0, 1.0, 0.0])
    design = np.c_[X_xor, np.ones(4)]
    coef, residual, _, _ = np.linalg.lstsq(design, y_xor, rcond=None)
    xor_pred = design @ coef
    assert np.allclose(xor_pred, 0.5) and round(float(residual[0]), 3) == 1.0

    fig = new_figure("A layer is a matrix: it moves the whole plane, linearly",
                     "Wx = one dot product per row = a mix of the columns; the columns are where e₁, e₂ land.   "
                     "AB = first B, then A.")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    lines = np.linspace(-2, 2, 9)
    fine = np.linspace(-2, 2, 50)
    for c in lines:
        for seg in (np.c_[np.full_like(fine, c), fine], np.c_[fine, np.full_like(fine, c)]):
            ax.plot(seg[:, 0], seg[:, 1], color=GRID, linewidth=0.9, zorder=1)
            img = seg @ M.T
            ax.plot(img[:, 0], img[:, 1], color=BLUE_LIGHT, linewidth=1.1, zorder=2)
    arrow(ax, (0, 0), M[:, 0], ORANGE, width=2.6, label="M e₁ = column 1 = (1.5, 0.3)")
    arrow(ax, (0, 0), M[:, 1], AQUA, width=2.6, label="M e₂ = column 2 = (0.8, 1.0)")
    ax.plot([], [], color=BLUE_LIGHT, linewidth=1.5, label="image of the grid")
    ax.set_xlim(-4.6, 4.6)
    ax.set_ylim(-3.6, 3.6)
    ax.set_aspect("equal")
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.legend(loc="upper left", fontsize=8.8, framealpha=0.9, frameon=True, edgecolor="none")
    ax.set_title("M = [[1.5, 0.8], [0.3, 1]]: lines stay straight")

    ax = fig.add_subplot(gs[0, 1])
    angles = np.linspace(0, 2 * np.pi, 200)
    circle = np.c_[np.cos(angles), np.sin(angles)]
    ax.plot(circle[:, 0], circle[:, 1], color=MUTED, linewidth=1.5, linestyle="--", label="unit circle")
    ax.scatter(*(blob @ M.T).T, s=6, color=BLUE_LIGHT, zorder=2, label="blob after M (seed 42)")
    ell = circle @ M.T
    ax.plot(ell[:, 0], ell[:, 1], color=BLUE, linewidth=2.2, label="image of the circle", zorder=3)
    for k, color in ((0, ORANGE), (1, AQUA)):
        arrow(ax, (0, 0), sigma[k] * U[:, k] * np.sign(U[0, k]), color, width=2.4,
              label=f"σ{'₁₂'[k]} = {sigma[k]:.2f} along U column {k + 1}")
    plane_axes(ax, (-2.3, 2.3), (-1.8, 3.2), "Circles become ellipses (SVD axes)")
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9, frameon=True, edgecolor="none")

    panel(fig.add_subplot(gs[0, 2]), "Three readings of W x", [
        "W = [[1, 2, 0], [0, 1, 3]],  x = (1, 1, 2)",
        "",
        "rows:     (1,2,0)·x = 3,   (0,1,3)·x = 7",
        "columns: 1·(1,0) + 1·(2,1) + 2·(0,3) = (3, 7)",
        "space:    columns = images of e₁, e₂, e₃",
        "",
        "A dense layer on a batch:  Y = X Wᵀ + b",
        "X (5×4) · Wᵀ (4×3) → Y (5×3)",
        "15 parameters, whatever the batch size.",
    ], spacing=0.088)

    ax = fig.add_subplot(gs[1, 0])
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    ax.add_patch(Polygon(square, closed=True, facecolor=GRID, edgecolor=MUTED, linewidth=1.5,
                         label="unit square"))
    for mat, color, light, name in ((SR, ORANGE, ORANGE_LIGHT, "S R: rotate 90°, then shear"),
                                    (RS, BLUE, BLUE_LIGHT, "R S: shear, then rotate 90°")):
        ax.add_patch(Polygon(square @ mat.T, closed=True, facecolor=light, edgecolor=color,
                             linewidth=2, alpha=0.6, label=name))
    ax.plot(*(SR @ [1, 0]), "o", color=ORANGE, markeredgecolor=INK, markersize=9, zorder=5)
    ax.plot(*(RS @ [1, 0]), "o", color=BLUE, markeredgecolor=INK, markersize=9, zorder=5)
    ax.annotate("e₁ → (1, 1)", SR @ [1, 0], xytext=(10, -4), textcoords="offset points",
                fontsize=10, color=ORANGE)
    ax.annotate("e₁ → (0, 1)", RS @ [1, 0], xytext=(8, 10), textcoords="offset points",
                fontsize=10, color=BLUE, ha="left")
    plane_axes(ax, (-2.2, 2.2), (-1.5, 2.4), "Order matters: S R ≠ R S")
    ax.legend(loc="lower center", fontsize=8.8, framealpha=0.9, frameon=True, edgecolor="none")

    ax = fig.add_subplot(gs[1, 1])
    pos = np.arange(4)
    width = 0.38
    ax.bar(pos - width / 2, y_xor, width=width - 0.04, color=ORANGE, label="XOR target", zorder=2)
    ax.bar(pos + width / 2, xor_pred, width=width - 0.04, color=BLUE,
           label="best affine fit (least squares)", zorder=2)
    for p, v in zip(pos, xor_pred):
        ax.text(p + width / 2, v + 0.03, f"{v:.1f}", ha="center", fontsize=10)
    ax.set_xticks(pos, ["(0, 0)", "(0, 1)", "(1, 0)", "(1, 1)"])
    ax.set_xlabel("input (x₁, x₂)")
    ax.set_ylim(0, 1.45)
    ax.set_ylabel("output")
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper left", fontsize=9.5)
    ax.set_title(f"No linear map does XOR: SSE = {residual[0]:.1f}")

    panel(fig.add_subplot(gs[1, 2]), "Stacked linear layers collapse", [
        r"$W_2(W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2"
        r" = (W_2W_1)\,\mathbf{x} + (W_2\mathbf{b}_1 + \mathbf{b}_2)$",
        "",
        "3 → 5 → 2 random layers vs the single",
        "2×3 layer W₂W₁ on 10 inputs (seed 42):",
        f"max difference {collapse_error:.1e}",
        "",
        "Any stack is one affine map, and the best",
        "affine fit to XOR predicts 0.5 everywhere.",
        "Depth needs a nonlinearity: notebook 03.",
    ], spacing=0.088)
    save(fig, name="02_matrix_multiplication_as_transformation.png")


# ================================================================ notebook 03
def d_sigmoid(z):
    s = sigmoid(z)
    return s * (1.0 - s)


def d_tanh(z):
    return 1.0 - np.tanh(z) ** 2


def d_relu(z):
    return np.where(z > 0, 1.0, 0.0)


GELU_C = np.sqrt(2.0 / np.pi)


def gelu(z):
    return 0.5 * z * (1.0 + np.tanh(GELU_C * (z + 0.044715 * z ** 3)))


def d_gelu(z):
    inner = GELU_C * (z + 0.044715 * z ** 3)
    d_inner = GELU_C * (1.0 + 3 * 0.044715 * z ** 2)
    return 0.5 * (1.0 + np.tanh(inner)) + 0.5 * z * (1.0 - np.tanh(inner) ** 2) * d_inner


def chain_gradient(activation, d_activation, x0, depth):
    z, gradient = x0, 1.0
    for _ in range(depth):
        gradient *= d_activation(z)
        z = activation(z)
    return gradient


def hinge_coefficients(target, knots):
    values = target(knots)
    slopes = np.diff(values) / np.diff(knots)
    return np.diff(np.r_[0.0, slopes])


def hinge_fit(x, knots, coefficients):
    return sum(c * relu(x - t) for c, t in zip(coefficients, knots))


def sheet_03_activation_functions():
    zp = np.array([-3.0, 0.0, 3.0])
    table = {
        "sigmoid": (sigmoid(zp), d_sigmoid(zp)),
        "tanh": (np.tanh(zp), d_tanh(zp)),
        "ReLU": (relu(zp), d_relu(zp)),
        "GELU": (gelu(zp), d_gelu(zp)),
    }
    assert [f"{v:.3f}" for v in table["sigmoid"][0]] == ["0.047", "0.500", "0.953"]
    assert [f"{v:.3f}" for v in table["sigmoid"][1]] == ["0.045", "0.250", "0.045"]
    assert [f"{v:.3f}" for v in table["tanh"][1]] == ["0.010", "1.000", "0.010"]
    assert [f"{v:.3f}" for v in table["GELU"][0]] == ["-0.004", "0.000", "2.996"]

    depths = np.arange(1, 31)
    chains = {name: np.array([chain_gradient(f, df, 0.5, d) for d in depths])
              for name, f, df in (("sigmoid", sigmoid, d_sigmoid), ("tanh", np.tanh, d_tanh),
                                  ("ReLU", relu, d_relu))}
    assert f"{chains['sigmoid'][9]:.2e}" == "3.48e-07" and f"{chains['tanh'][9]:.2e}" == "2.23e-01"
    assert f"{chains['sigmoid'][19]:.2e}" == "1.14e-13" and chains["ReLU"][29] == 1.0

    # XOR with two ReLU units (Example 2 / 4.3)
    X_xor = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    W1, b1 = np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([0.0, -1.0])
    W2 = np.array([[1.0, -2.0]])
    out_relu = (relu(X_xor @ W1.T + b1) @ W2.T).ravel()
    out_lin = ((X_xor @ W1.T + b1) @ W2.T).ravel()
    assert out_relu.tolist() == [0.0, 1.0, 1.0, 0.0] and out_lin.tolist() == [2.0, 1.0, 1.0, 0.0]

    # sin from four hinges (Example 3 / 4.4)
    knots = np.array([0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
    coefficients = hinge_coefficients(np.sin, knots)
    assert np.round(coefficients, 3).tolist() == [0.9, -0.527, -0.746, -0.527]
    x = np.linspace(0, np.pi, 500)
    approx = hinge_fit(x, knots[:-1], coefficients)
    err4 = np.abs(np.sin(x) - approx).max()
    assert round(float(err4), 4) == 0.0704
    errs = {}
    for n in (8, 16, 32):
        kn = np.linspace(0, np.pi, n + 1)
        errs[n] = np.abs(np.sin(x) - hinge_fit(x, kn[:-1], hinge_coefficients(np.sin, kn))).max()
    assert [f"{errs[n]:.4f}" for n in (8, 16, 32)] == ["0.0188", "0.0048", "0.0012"]

    fig = new_figure("Activations bend space, and their slopes multiply into every gradient",
                     "y = W₂ σ(W₁x + b₁) + b₂.   σ′ = σ(1 − σ) ≤ ¼,   tanh′ = 1 − tanh² ≤ 1,   "
                     "ReLU′ = 1 for z > 0 (and 0 below)")
    gs = grid(fig, top=0.84, wspace=0.3)
    styles = {"sigmoid": BLUE, "tanh": AQUA, "ReLU": ORANGE, "GELU": INK2}
    z = np.linspace(-5, 5, 500)
    funcs = {"sigmoid": (sigmoid, d_sigmoid), "tanh": (np.tanh, d_tanh), "ReLU": (relu, d_relu),
             "GELU": (gelu, d_gelu)}

    ax = fig.add_subplot(gs[0, 0])
    for name, (f, _) in funcs.items():
        ax.plot(z, f(z), color=styles[name], linewidth=2.2, linestyle="--" if name == "GELU" else "-",
                label=name)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_ylim(-1.5, 3.5)
    ax.set_xlabel("z")
    ax.set_ylabel("f(z)")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=9.5)
    ax.set_title("The activations")

    ax = fig.add_subplot(gs[0, 1])
    for side in (-1, 1):
        ax.axvspan(3 * side, 5 * side, color=GRID, alpha=0.6, zorder=0)
    for name, (_, df) in funcs.items():
        ax.plot(z, df(z), color=styles[name], linewidth=2.2, linestyle="--" if name == "GELU" else "-",
                label=name)
    ax.axhline(0.25, color=BLUE, linestyle=":", linewidth=1.2)
    ax.text(-4.9, 0.29, "sigmoid max ¼", fontsize=9.5, color=BLUE)
    ax.text(4.0, 0.62, "saturated:\nσ′(3) = 0.045\ntanh′(3) = 0.010", fontsize=9, color=INK2,
            ha="center", va="center")
    ax.set_ylim(-0.25, 1.3)
    ax.set_xlim(-5, 5)
    ax.set_xlabel("z")
    ax.set_ylabel("f′(z)")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=9.5)
    ax.set_title("Their derivatives: S-curves go flat")

    ax = fig.add_subplot(gs[0, 2])
    for name in ("sigmoid", "tanh", "ReLU"):
        ax.semilogy(depths, chains[name], marker="o", markersize=3.5, linewidth=2, color=styles[name],
                    label=name)
    ax.annotate(f"depth 10: {chains['sigmoid'][9]:.1e}", (10, chains["sigmoid"][9]),
                xytext=(14, 1e-5), fontsize=10, color=BLUE,
                arrowprops=dict(arrowstyle="-", color=BLUE, linewidth=0.8))
    ax.annotate(f"depth 10: {chains['tanh'][9]:.2f}", (10, chains["tanh"][9]), xytext=(12, 2e-3),
                fontsize=10, color=AQUA, arrowprops=dict(arrowstyle="-", color=AQUA, linewidth=0.8))
    ax.set_ylim(1e-20, 10)
    ax.set_xlabel("depth (activations passed)")
    ax.set_ylabel("product of slopes (log)")
    ax.grid(True, which="major")
    ax.legend(loc="lower left", fontsize=9.5)
    ax.set_title("Vanishing gradients (x₀ = 0.5, w = 1)")

    ax = fig.add_subplot(gs[1, 0])
    s = np.linspace(-0.5, 2.5, 300)
    ax.plot(s, relu(s) - 2 * relu(s - 1), color=ORANGE, linewidth=2.4,
            label="h₁ − 2h₂ with ReLU: the tent")
    ax.plot(s, s - 2 * (s - 1), color=MUTED, linewidth=1.8, linestyle="--",
            label="identity instead: a line, 2 − s")
    s_pts = X_xor.sum(axis=1)
    ax.scatter(s_pts, out_relu, s=110, color=ORANGE, edgecolor=INK, zorder=5, label="XOR, all four correct")
    ax.scatter([0], [out_lin[0]], s=90, color=MUTED, edgecolor=INK, zorder=5, marker="X")
    ax.annotate("(0,0) → 2 ✗", (0, 2), xytext=(10, 4), textcoords="offset points", fontsize=10, color=INK2)
    ax.annotate("(1,0), (0,1) → 1", (1, 1), xytext=(8, 8), textcoords="offset points", fontsize=10)
    ax.annotate("(1,1) → 0", (2, 0), xytext=(-10, -22), textcoords="offset points", fontsize=10,
                ha="right")
    ax.set_xlabel("s = x₁ + x₂")
    ax.set_ylabel("network output y")
    ax.set_ylim(-0.6, 2.9)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.8)
    ax.set_title("XOR with two ReLUs: h = ReLU(s), ReLU(s − 1)")

    ax = fig.add_subplot(gs[1, 1])
    for k, (c, t) in enumerate(zip(coefficients, knots[:-1])):
        ax.plot(x, c * relu(x - t), color=BLUE_LIGHT, linewidth=1.3,
                label="the 4 hinges cₖ ReLU(x − tₖ)" if k == 0 else None)
        ax.axvline(t, color=GRID, linewidth=1, zorder=0)
    ax.plot(x, np.sin(x), color=INK2, linewidth=2, linestyle="--", label="sin x")
    ax.plot(x, approx, color=ORANGE, linewidth=2.4, label=f"sum of 4: max error {err4:.3f}")
    ax.plot([], [], " ", label=f"8 units: {errs[8]:.4f},  16: {errs[16]:.4f}")
    ax.set_ylim(-0.75, 1.35)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=8.8, framealpha=1, facecolor=SURFACE, frameon=True, edgecolor="none")
    ax.set_title("ReLU hinges add up to any curve")

    rows = []
    for name, (vals, slopes) in table.items():
        rows.append(f"`{name:<7}" + "".join(f"{v:7.3f}" for v in vals) + " |" +
                    "".join(f"{v:7.3f}" for v in slopes) + "`")
    panel(fig.add_subplot(gs[1, 2]), "At z = −3, 0, 3: value | slope", [
        "`" + " " * 7 + "".join(f"{h:>7}" for h in ("−3", "0", "3")) + " |" +
        "".join(f"{h:>7}" for h in ("−3", "0", "3")) + "`",
        *rows,
        "",
        "Hidden layers: ReLU (cheap, slope 1, but a",
        "unit with z < 0 everywhere is dead);",
        "GELU in transformers; sigmoid only at the",
        "output. Hinge cₖ = slope change at knot tₖ.",
    ], spacing=0.083, fontsize=10.8)
    save(fig, name="03_activation_functions.png")


# ================================================================ notebook 04
def gbox(ax, center, title, value, grad, w=1.7, h=0.95):
    cx, cy = center
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=CARD_LIGHT, edgecolor=INK2, linewidth=1.4, zorder=3))
    ax.text(cx, cy + 0.17, title, ha="center", va="center", fontsize=12.5, weight="bold", zorder=4)
    ax.text(cx, cy - 0.2, f"= {value:g}", ha="center", va="center", fontsize=12, color=INK, zorder=4)
    ax.text(cx, cy - h / 2 - 0.25, grad, ha="center", va="center", fontsize=11.5, color=ORANGE,
            weight="bold", zorder=4)


CARD_LIGHT = "#f7f6f2"


def sheet_04_chain_rule():
    # Example 2 / 4.2: f = (x + y) * (x * y) at (2, 3)
    x, y = 2.0, 3.0
    s, p = x + y, x * y
    f = s * p
    g = {"f": 1.0}
    g["s"], g["p"] = g["f"] * p, g["f"] * s
    gx_via_s, gx_via_p = g["s"] * 1.0, g["p"] * y
    gy_via_s, gy_via_p = g["s"] * 1.0, g["p"] * x
    g["x"], g["y"] = gx_via_s + gx_via_p, gy_via_s + gy_via_p
    assert (s, p, f) == (5.0, 6.0, 30.0) and (g["x"], g["y"]) == (21.0, 16.0)
    assert g["x"] == 2 * x * y + y ** 2 and g["y"] == x ** 2 + 2 * x * y

    # Example 1 / 4.3: a sigmoid neuron with squared error
    w, b, x_in, y_t = 0.5, 0.0, 2.0, 1.0
    a = sigmoid(w * x_in + b)
    dL_da, da_dz = 2 * (a - y_t), a * (1 - a)
    dL_dz = dL_da * da_dz
    assert (f"{a:.4f}", f"{(a - y_t) ** 2:.4f}", f"{dL_dz * x_in:.6f}") == ("0.7311", "0.0723", "-0.211508")

    # Example 4: backward through a linear layer
    W = np.array([[1.0, 2.0], [0.0, 1.0]])
    y_out = W @ np.array([1.0, 1.0])
    assert (W.T @ y_out).tolist() == [3.0, 7.0]

    # 4.6: finite-difference error vs step size
    def central(fn, x0, h):
        return (fn(x0 + h) - fn(x0 - h)) / (2 * h)

    step_sizes = np.logspace(-1, -12, 45)
    central_errors = np.array([abs(central(np.exp, 1.0, h) - np.e) for h in step_sizes])
    forward_errors = np.array([abs((np.exp(1.0 + h) - np.exp(1.0)) / h - np.e) for h in step_sizes])
    best = np.argmin(central_errors)
    assert f"{step_sizes[best]:.0e}" == "3e-06" and f"{central_errors[best]:.1e}" == "3.3e-11"

    # 5.3: loss surface of the neuron on four points
    data_x = np.array([2.0, -1.0, 0.5, 3.0])
    data_y = np.array([1.0, 0.0, 1.0, 1.0])

    def dataset_loss(wv, bv):
        return np.sum((sigmoid(wv[..., None] * data_x + bv[..., None]) - data_y) ** 2, axis=-1)

    def dataset_gradient(wv, bv):
        av = sigmoid(wv * data_x + bv)
        dz = 2 * (av - data_y) * av * (1 - av)
        return np.array([np.sum(dz * data_x), np.sum(dz)])

    grad0 = dataset_gradient(0.5, 0.0)
    assert np.round(grad0, 4).tolist() == [-0.66, -0.1983]

    fig = new_figure("Backpropagation in miniature: multiply along each path, add over paths",
                     "∂f/∂x = Σᵢ ∂f/∂uᵢ · ∂uᵢ/∂x.   Forward pass stores values; backward pass multiplies "
                     "upstream gradient × local derivative, node by node.")
    gs = grid(fig, top=0.84, wspace=0.38)

    ax = fig.add_subplot(gs[0, 0:2])
    ax.set_xlim(-1.2, 10.4)
    ax.set_ylim(-0.75, 3.15)
    ax.axis("off")
    ax.set_title("f = (x + y)·(x·y) at x = 2, y = 3:  forward values (black),  ∂f/∂(·) (orange)")
    P = {"x": (0, 2.5), "y": (0, 0.0), "s": (4.5, 2.5), "p": (4.5, 0.0), "f": (8.9, 1.25)}
    titles = {"x": "x", "y": "y", "s": "s = x + y", "p": "p = x · y", "f": "f = s · p"}
    vals = {"x": x, "y": y, "s": s, "p": p, "f": f}
    grads = {"x": f"∂f/∂x = {gx_via_s:g} + {gx_via_p:g} = {g['x']:g}",
             "y": f"∂f/∂y = {gy_via_s:g} + {gy_via_p:g} = {g['y']:g}",
             "s": f"∂f/∂s = {g['s']:g}", "p": f"∂f/∂p = {g['p']:g}", "f": "∂f/∂f = 1"}
    half = {"x": 0.85, "y": 0.85, "s": 1.0, "p": 1.0, "f": 1.0}
    edges = [("x", "s", "local 1  →  6·1 = 6", 0.5, (0, 0.2)),
             ("y", "s", "local 1  →  6·1 = 6", 0.66, (0.0, 0.0)),
             ("x", "p", "local y = 3  →  5·3 = 15", 0.66, (0.0, 0.0)),
             ("y", "p", "local x = 2  →  5·2 = 10", 0.5, (0, -0.2)),
             ("s", "f", "local p = 6", 0.45, (0, 0.24)),
             ("p", "f", "local s = 5", 0.45, (0, -0.24))]
    for a_, b_, label, frac, off in edges:
        p0, p1 = np.array(P[a_]), np.array(P[b_])
        start, end = p0 + np.array([half[a_], 0]), p1 - np.array([half[b_] + 0.04, 0])
        ax.annotate("", xy=end, xytext=start, zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, linewidth=1.3, mutation_scale=13))
        m = start + (end - start) * frac
        ax.text(m[0] + off[0], m[1] + off[1], label, ha="center", va="center", fontsize=10, color=INK2,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.2), zorder=5)
    for key in P:
        gbox(ax, P[key], titles[key], vals[key], grads[key], w=1.7 if key in "xy" else 2.0)

    panel(fig.add_subplot(gs[0, 2]), "The two passes", [
        "Forward: evaluate nodes in order, keep values.",
        "Backward: start with ∂f/∂f = 1, visit nodes in",
        "reverse, pass  upstream × local  to each input,",
        "and add (+=) where paths merge.",
        "",
        "x feeds both s and p, so it collects",
        "6 (via s) + 15 (via p) = 21 = 2xy + y².",
        "",
        "Each node needs only its own local rule:",
        "add → 1, 1;   multiply → the other input;",
        "σ → u(1 − u), using the stored output u.",
    ], spacing=0.078, fontsize=12)

    ax = fig.add_subplot(gs[1, 0])
    wg, bg = np.meshgrid(np.linspace(-2, 4, 160), np.linspace(-3, 3, 160))
    lg = dataset_loss(wg, bg)
    filled = ax.contourf(wg, bg, lg, levels=20, cmap=SEQ.reversed())
    ax.contour(wg, bg, lg, levels=20, colors="white", linewidths=0.5, alpha=0.6)
    w0, b0 = 0.5, 0.0
    arrow(ax, (w0, b0), (w0 + 2 * grad0[0], b0 + 2 * grad0[1]), ORANGE, width=2.6, zorder=6)
    arrow(ax, (w0, b0), (w0 - 2 * grad0[0], b0 - 2 * grad0[1]), AQUA, width=2.6, zorder=6)
    ax.plot(w0, b0, "o", color=INK, markersize=7, zorder=7)
    ax.text(-0.9, -1.25, "∇L = (−0.66, −0.20)\nuphill (drawn ×2)", fontsize=9.5,
            color=INK, ha="center",
            bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.85, pad=1.5))
    ax.text(1.95, 0.85, "−∇L: downhill,\nnext notebook", fontsize=9.5, color=INK, ha="center",
            bbox=dict(facecolor=SURFACE, edgecolor="none", alpha=0.85, pad=1.5))
    cbar = fig.colorbar(filled, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("L(w, b)")
    cbar.outline.set_visible(False)
    ax.set_xlabel("weight w")
    ax.set_ylabel("bias b")
    ax.set_title("σ-neuron on 4 points: gradient at (0.5, 0)")

    ax = fig.add_subplot(gs[1, 1])
    ax.loglog(step_sizes, central_errors, marker="o", markersize=3.5, linewidth=2, color=ORANGE,
              label="central  (f(x+h) − f(x−h)) / 2h")
    ax.loglog(step_sizes, forward_errors, marker="s", markersize=3.5, linewidth=2, color=BLUE,
              label="forward  (f(x+h) − f(x)) / h")
    ax.axvline(step_sizes[best], color=INK2, linestyle="--", linewidth=1)
    ax.annotate(f"best h ≈ {step_sizes[best]:.0e}\nerror {central_errors[best]:.1e}",
                (step_sizes[best], central_errors[best]), xytext=(2e-7, 1e-13), fontsize=10,
                arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8))
    ax.text(2e-2, 1e-11, "truncation\n∝ h² (central)", fontsize=9.5, color=INK2, ha="center")
    ax.text(3e-11, 3e-3, "rounding\n∝ 1/h", fontsize=9.5, color=INK2, ha="center")
    ax.invert_xaxis()
    ax.set_ylim(1e-14, 1e1)
    ax.set_xlabel("step size h (shrinking →)")
    ax.set_ylabel("|error| of d/dx eˣ at x = 1")
    ax.grid(True, which="major")
    ax.legend(loc="upper center", fontsize=9)
    ax.set_title("The finite-difference check")

    panel(fig.add_subplot(gs[1, 2]), "Neurons and layers", [
        "Neuron a = σ(wx + b), loss L = (a − y)²,",
        "at w = 0.5, b = 0, x = 2, y = 1:",
        f"∂L/∂a · ∂a/∂z · ∂z/∂w = {dL_da:.4f} · {da_dz:.4f} · 2",
        f"  = {dL_dz * x_in:.4f}  (finite difference agrees, 2e-11)",
        "",
        "Vectors: Jacobian of Wx is W, of σ(z) is",
        "diag(σ′(z)); the chain rule is their product.",
        "Gradient back through a layer:  ∇ₓL = Wᵀ ∇ᵧL",
        "W = [[1, 2], [0, 1]], ∇ᵧL = (3, 1) → (3, 7).",
        "",
        "Reverse mode: all p partials in one pass.",
    ], spacing=0.077, fontsize=12)
    save(fig, name="04_chain_rule_and_computation_graphs.png")


# ================================================================ notebook 05
def gradient_descent(gradient, x0, learning_rate, steps):
    x = np.array(x0, dtype=float)
    path = [x.copy()]
    for _ in range(steps):
        x = x - learning_rate * gradient(x)
        path.append(x.copy())
    return np.array(path)


def momentum_descent(gradient, x0, learning_rate, steps, beta=0.9):
    x = np.array(x0, dtype=float)
    velocity = np.zeros_like(x)
    path = [x.copy()]
    for _ in range(steps):
        velocity = beta * velocity + gradient(x)
        x = x - learning_rate * velocity
        path.append(x.copy())
    return np.array(path)


def adam(gradient, x0, learning_rate, steps, beta1=0.9, beta2=0.999, epsilon=1e-8):
    x = np.array(x0, dtype=float)
    m, v = np.zeros_like(x), np.zeros_like(x)
    path = [x.copy()]
    for t in range(1, steps + 1):
        g = gradient(x)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g ** 2
        x = x - learning_rate * (m / (1 - beta1 ** t)) / (np.sqrt(v / (1 - beta2 ** t)) + epsilon)
        path.append(x.copy())
    return np.array(path)


def steps_to_converge(gradient, x0, learning_rate, target, tolerance=1e-3, max_steps=1000):
    x = np.array(x0, dtype=float)
    for step in range(1, max_steps + 1):
        x = x - learning_rate * gradient(x)
        if np.linalg.norm(x - target) < tolerance:
            return step
        if not np.all(np.isfinite(x)) or np.linalg.norm(x - target) > 1e6:
            return np.inf
    return np.inf


def first_step_within(path, tolerance):
    inside = np.where(np.linalg.norm(path, axis=1) < tolerance)[0]
    return int(inside[0]) if inside.size else None


def sheet_05_gradient_descent():
    def grad_1d(x):
        return 2.0 * (x - 3.0)

    lrs = (0.1, 0.5, 0.9, 1.1)
    paths_1d = {lr: gradient_descent(grad_1d, 0.0, lr, 20) for lr in lrs}
    assert [f"{paths_1d[lr][3]:.3f}" for lr in lrs] == ["1.464", "3.000", "4.536", "8.184"]
    assert f"{paths_1d[1.1][20]:.3f}" == "-112.013"

    learning_rates = np.linspace(0.02, 1.05, 200)
    step_counts = np.array([steps_to_converge(grad_1d, 0.0, lr, 3.0) for lr in learning_rates])
    checks = {lr: steps_to_converge(grad_1d, 0.0, lr, 3.0) for lr in (0.1, 0.3, 0.5, 0.9, 0.99, 1.01)}
    assert checks == {0.1: 36, 0.3: 9, 0.5: 1, 0.9: 36, 0.99: 397, 1.01: np.inf}

    start = np.array([10.0, 1.0])

    def grad_valley(pt):
        return np.array([2.0 * pt[0], 200.0 * pt[1]])

    valley = {
        "gradient descent, η = 0.0099": gradient_descent(grad_valley, start, 2 / 202, 300),
        "momentum, η = 0.01, β = 0.9": momentum_descent(grad_valley, start, 0.01, 300),
        "Adam, η = 0.5": adam(grad_valley, start, 0.5, 300),
    }
    first = {name: first_step_within(path, 0.05) for name, path in valley.items()}
    assert list(first.values()) == [266, 60, 55]

    # 4.5: batch vs mini-batch vs stochastic, with the notebook's rng(42) sequence
    rng = np.random.default_rng(42)
    n_samples, n_features = 256, 5
    X_data = rng.normal(size=(n_samples, n_features))
    w_true = np.array([2.0, -1.0, 0.5, 3.0, -2.0])
    y_data = X_data @ w_true + 0.5 * rng.normal(size=n_samples)

    def mse_loss(wv):
        return np.mean((X_data @ wv - y_data) ** 2)

    def minibatch_sgd(batch_size, epochs, learning_rate):
        wv = np.zeros(n_features)
        losses = [mse_loss(wv)]
        for _ in range(epochs):
            order = rng.permutation(n_samples)
            for begin in range(0, n_samples, batch_size):
                batch = order[begin:begin + batch_size]
                Xb, yb = X_data[batch], y_data[batch]
                wv = wv - learning_rate * 2.0 / len(yb) * Xb.T @ (Xb @ wv - yb)
                losses.append(mse_loss(wv))
        return np.array(losses)

    runs = {name: minibatch_sgd(bs, 20, 0.05) for name, bs in
            (("batch, B = 256", 256), ("mini-batch, B = 16", 16), ("stochastic, B = 1", 1))}
    assert [f"{r[-1]:.4f}" for r in runs.values()] == ["0.6283", "0.2948", "0.3711"]
    floor = mse_loss(w_true)
    assert f"{floor:.4f}" == "0.2994"

    fig = new_figure("Gradient descent: step against the gradient; curvature sets the step size",
                     "θ ← θ − η ∇L.   On f = ½ a x² each step multiplies the error by (1 − ηa): "
                     "one step at η = 1/a, converge for η < 2/a, diverge beyond.")
    gs = grid(fig, top=0.84, wspace=0.3)

    ax = fig.add_subplot(gs[0, 0])
    colors = {0.1: AQUA, 0.5: INK2, 0.9: BLUE, 1.1: ORANGE}
    for lr in lrs:
        path = paths_1d[lr][:13]
        ax.plot(range(len(path)), path, "o-", color=colors[lr], markersize=4, linewidth=1.6,
                label=f"η = {lr}  (factor {1 - 2 * lr:+.1f})")
    ax.axhline(3, color=INK, linewidth=1, linestyle=":", label="minimum x* = 3")
    ax.set_ylim(-11, 14)
    ax.set_xlabel("step k")
    ax.set_ylabel("xₖ")
    ax.grid(True)
    ax.legend(loc="lower center", fontsize=8.8, ncol=2, framealpha=1, facecolor=SURFACE, frameon=True,
              edgecolor="none")
    ax.set_title("f(x) = (x − 3)², a = 2, from x₀ = 0")

    ax = fig.add_subplot(gs[0, 1])
    finite = np.isfinite(step_counts)
    ax.axvspan(0.5, 1.0, color=ORANGE_LIGHT, alpha=0.35, zorder=0)
    ax.axvspan(1.0, 1.05, color=ORANGE, alpha=0.25, zorder=0)
    ax.plot(learning_rates[finite], step_counts[finite], color=BLUE, linewidth=2.2)
    ax.axvline(0.5, color=AQUA, linestyle="--", linewidth=1.4)
    ax.axvline(1.0, color=ORANGE, linestyle="--", linewidth=1.4)
    ax.text(0.47, 300, "η = 1/a:\n1 step", fontsize=10, color=AQUA, ha="right")
    ax.text(0.75, 300, "overshoot,\nstill converges", fontsize=10, color=INK2, ha="center")
    ax.text(1.04, 1.4, "diverges", fontsize=10, color=ORANGE, ha="right", rotation=90, va="bottom")
    for lr in (0.1, 0.9):
        ax.annotate(f"{checks[lr]} steps", (lr, checks[lr]), xytext=(0, 10), textcoords="offset points",
                    fontsize=9.5, ha="center", color=INK2)
    ax.set_yscale("log")
    ax.set_ylim(0.7, 1500)
    ax.set_xlim(0, 1.06)
    ax.set_xlabel("learning rate η")
    ax.set_ylabel("steps until |x − 3| < 0.001")
    ax.grid(True, which="major")
    ax.set_title("Steps to converge vs learning rate")

    panel(fig.add_subplot(gs[0, 2]), "The learning-rate rule", [
        "x ← (1 − ηa) x  after each step:",
        "",
        "`0 < η < 1/a     factor in (0, 1)    creep`",
        "`η = 1/a         factor 0            1 step`",
        "`1/a < η < 2/a   factor in (−1, 0)   bounce in`",
        "`η > 2/a         factor < −1         diverge`",
        "",
        "Several axes: η must obey the steepest one",
        "(η < 2/b), so flat directions crawl and the",
        "path zig-zags; cost grows with κ = b/a.",
    ], spacing=0.085, fontsize=12)

    ax = fig.add_subplot(gs[1, 0:2])
    xx, yy = np.meshgrid(np.linspace(-4, 11, 300), np.linspace(-1.3, 1.3, 300))
    ax.contour(xx, yy, xx ** 2 + 100 * yy ** 2, levels=np.logspace(-1, 2.2, 16), colors=MUTED,
               linewidths=0.7, alpha=0.7)
    for (name, path), color in zip(valley.items(), (ORANGE, BLUE, AQUA)):
        ax.plot(path[:100, 0], path[:100, 1], "o-", color=color, markersize=2.5, linewidth=1.1,
                alpha=0.9, label=f"{name}: |p| < 0.05 after {first[name]} steps")
    ax.plot(0, 0, "*", color=INK, markersize=15, zorder=5)
    ax.plot(*start, "s", color=INK, markersize=7, zorder=5)
    ax.text(10, 1.08, "start (10, 1)", fontsize=10, ha="center")
    ax.set_xlim(-4, 11)
    ax.set_ylim(-1.3, 1.3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="lower left", fontsize=9.5, framealpha=0.92, frameon=True, edgecolor="none")
    ax.set_title("Valley f = x² + 100y² (κ = 100), first 100 steps: plain descent zig-zags")

    ax = fig.add_subplot(gs[1, 2])
    for (name, losses), color in zip(runs.items(), (ORANGE, BLUE, AQUA)):
        ax.semilogy(np.linspace(0, 20, len(losses)), losses, color=color,
                    linewidth=2 if len(losses) < 100 else 0.8, alpha=0.9,
                    label=f"{name}: {losses[-1]:.3f}")
    ax.axhline(floor, color=INK2, linestyle="--", linewidth=1.2, label=f"true weights (noise floor): {floor:.3f}")
    ax.set_xlabel("epochs")
    ax.set_ylabel("full-data MSE (log)")
    ax.grid(True, which="major")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Same η = 0.05, three batch sizes")
    save(fig, name="05_gradient_descent.png")


if __name__ == "__main__":
    sheet_01_vectors_and_dot_products()
    sheet_02_matrix_multiplication()
    sheet_03_activation_functions()
    sheet_04_chain_rule()
    sheet_05_gradient_descent()
