#!/usr/bin/env python3
"""Concept sheets for prerequisites notebooks 06-10 (backpropagation to attention).

One page per notebook that summarizes its central idea. Every number is computed here from
the same data, weights, learning rates, epochs and random seeds the notebook uses (the
notebooks share one rng = np.random.default_rng(42) per notebook, so its draws are replayed
in the notebook's order), and is checked with asserts against the values the notebook prints
or its worked examples. Those values are written into the asserts, because committed notebooks
carry no outputs: update them when a notebook's printed numbers change.
Images are written to prerequisites/img/ (files 06_... to 10_...).

Run from anywhere:  python scripts/make_prerequisites_06_10_concept_images.py
"""
import math
from functools import partial

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

from viz_style import (REPO, SURFACE, INK, INK2, MUTED, GRID, BLUE, BLUE_LIGHT, ORANGE, AQUA, SEQ,
                       new_figure, grid, heat, panel)
from viz_style import save as _save

LESSON = REPO / "prerequisites"
save = partial(_save, folder=LESSON / "img")

ORANGE_LIGHT = "#f8c9b3"
AQUA_LIGHT = "#b9e6d4"
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_orange", ["#1c5cab", "#86b6ef", "#f3f2ee", "#f4a582", "#c4441a"])
GRAY = LinearSegmentedColormap.from_list("gray_ink", ["#0b0b0b", "#fcfcfb"])
CLASS_COLORS = [BLUE, ORANGE, AQUA]
CLASS_LIGHT = ListedColormap([BLUE_LIGHT, ORANGE_LIGHT, AQUA_LIGHT])


# ================================================================ helpers
def softmax(z):
    z = np.asarray(z, dtype=float)
    shifted = z - z.max(axis=-1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / exp_z.sum(axis=-1, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def one_hot(labels, n_classes):
    Y = np.zeros((len(labels), n_classes))
    Y[np.arange(len(labels)), labels] = 1.0
    return Y


def box_node(ax, x, y, lines, color, w=1.5, h=0.9, fontsize=10):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=color, edgecolor="none", zorder=3))
    n = len(lines)
    for k, (text, tcolor, weight) in enumerate(lines):
        ax.text(x, y + (n - 1) / 2 * 0.27 - k * 0.27, text, ha="center", va="center",
                fontsize=fontsize, color=tcolor, weight=weight, zorder=4)


def arrow(ax, p, q, color=MUTED, lw=1.3, style="-|>"):
    ax.annotate("", xy=q, xytext=p, zorder=2,
                arrowprops=dict(arrowstyle=style, color=color, linewidth=lw, mutation_scale=12))


def diagram_axes(ax, xlim, ylim, title):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    ax.set_title(title)


def class_regions(ax, gx, gy, grid_class):
    ax.contourf(gx, gy, grid_class, levels=[-0.5, 0.5, 1.5, 2.5], cmap=CLASS_LIGHT)
    ax.contour(gx, gy, grid_class, levels=[0.5, 1.5], colors=INK, linewidths=1.0, alpha=0.6)


def class_points(ax, X, y, s=22, labels=True):
    for k, color in enumerate(CLASS_COLORS):
        ax.scatter(X[y == k, 0], X[y == k, 1], s=s, color=color, edgecolor=INK, linewidth=0.4, zorder=4,
                   label=f"class {k}" if labels else None)


def no_spines(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)


def matrix_table(ax, M, title, fmt="{:+.0f}", vmax=None, fontsize=11, cmap=DIVERGING):
    """Small signed matrix drawn as coloured cells with the numbers written in."""
    M = np.asarray(M, float)
    vmax = vmax or np.abs(M).max() or 1.0
    ax.pcolormesh(np.arange(M.shape[1] + 1), np.arange(M.shape[0] + 1), M, cmap=cmap,
                  vmin=-vmax, vmax=vmax, edgecolors=SURFACE, linewidth=2)
    ax.set_xlim(0, M.shape[1])
    ax.set_ylim(M.shape[0], 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    no_spines(ax)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j + 0.5, i + 0.5, fmt.format(v), ha="center", va="center", fontsize=fontsize,
                    color="white" if abs(v) / vmax > 0.6 else INK)
    ax.set_title(title, fontsize=11.5)


# ================================================================ notebook 06: the scalar autograd engine
class Value:
    """The notebook's Value class, verbatim in behaviour (graph recorded on the forward pass)."""

    def __init__(self, data, parents=(), op="", label=""):
        self.data = float(data)
        self.grad = 0.0
        self._parents = tuple(parents)
        self._op = op
        self._backward = lambda: None
        self.label = label

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, exponent):
        out = Value(self.data ** exponent, (self,), f"**{exponent}")

        def _backward():
            self.grad += exponent * self.data ** (exponent - 1) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        out = Value(math.exp(self.data), (self,), "exp")

        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        out = Value(math.tanh(self.data), (self,), "tanh")

        def _backward():
            self.grad += (1.0 - out.data ** 2) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0.0, self.data), (self,), "relu")

        def _backward():
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad
        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other)

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return other + (-self)

    def backward(self):
        order, seen = [], set()

        def build_order(node):
            if node not in seen:
                seen.add(node)
                for parent in node._parents:
                    build_order(parent)
                order.append(node)
        build_order(self)
        self.grad = 1.0
        for node in reversed(order):
            node._backward()


def gradient_check(build, leaves, h=1e-6):
    """The notebook's check: worst relative error, plus the two gradient lists."""
    output = build()
    for leaf in leaves:
        leaf.grad = 0.0
    output.backward()
    analytic = [leaf.grad for leaf in leaves]
    numeric, worst = [], 0.0
    for leaf, grad_engine in zip(leaves, analytic):
        original = leaf.data
        leaf.data = original + h
        plus = build().data
        leaf.data = original - h
        minus = build().data
        leaf.data = original
        grad_numeric = (plus - minus) / (2 * h)
        numeric.append(grad_numeric)
        worst = max(worst, abs(grad_engine - grad_numeric) / (abs(grad_engine) + abs(grad_numeric) + 1e-12))
    return worst, analytic, numeric


class Neuron:
    def __init__(self, rng, n_inputs, activation="tanh"):
        self.w = [Value(rng.uniform(-1, 1)) for _ in range(n_inputs)]
        self.b = Value(0.0)
        self.activation = activation

    def __call__(self, x):
        z = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        if self.activation == "tanh":
            return z.tanh()
        return z

    def parameters(self):
        return self.w + [self.b]


class MLP:
    def __init__(self, rng, sizes, activation="tanh"):
        self.layers = []
        for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            act = "linear" if i == len(sizes) - 2 else activation
            self.layers.append([Neuron(rng, n_in, act) for _ in range(n_out)])

    def __call__(self, x):
        for layer in self.layers:
            x = [neuron(x) for neuron in layer]
        return x[0] if len(x) == 1 else x

    def parameters(self):
        return [p for layer in self.layers for neuron in layer for p in neuron.parameters()]

    def numpy_forward(self, X):
        """Same network on a batch with numpy (for drawing the decision boundary on a grid)."""
        A = X
        for k, layer in enumerate(self.layers):
            W = np.array([[w.data for w in neuron.w] for neuron in layer]).T
            b = np.array([neuron.b.data for neuron in layer])
            A = A @ W + b
            if k < len(self.layers) - 1:
                A = np.tanh(A)
        return A[:, 0]


def sheet_06_backpropagation():
    # Example 1: L = (ab + c)^2
    a, b, c = Value(2.0, label="a"), Value(-1.0, label="b"), Value(3.0, label="c")
    p = a * b
    u = p + c
    L = u ** 2
    L.backward()
    assert (a.grad, b.grad, c.grad, p.grad, u.grad, L.grad) == (-2.0, 4.0, 2.0, 2.0, 2.0, 1.0)
    worst_ex1, _, _ = gradient_check(lambda: (a * b + c) ** 2, [a, b, c])
    assert f"{worst_ex1:.1e}" == "8.4e-11"

    # Example 2: the tanh neuron
    x1, x2 = Value(2.0), Value(0.0)
    w1, w2 = Value(-3.0), Value(1.0)
    bias = Value(6.8813735870195432)
    neuron_leaves = [w1, w2, bias, x1, x2]
    worst_ex2, analytic, numeric = gradient_check(lambda: (w1 * x1 + w2 * x2 + bias).tanh(), neuron_leaves)
    assert f"{worst_ex2:.1e}" == "7.0e-11"
    assert np.allclose(analytic, [1.0, 0.0, 0.5, -1.5, 0.5])
    q, r = Value(0.7), Value(-1.3)
    messy = lambda: ((q * r).exp() + (q - r) ** 3).relu() * (r ** -1) + q.tanh() * 2 - 1
    worst_messy, _, _ = gradient_check(messy, [q, r])
    assert f"{worst_messy:.1e}" == "1.3e-10"

    # replay the notebook's rng: net [2,8,8,1], toy_net [3,4,4,1], the moons, moons_net
    rng = np.random.default_rng(42)
    net = MLP(rng, [2, 8, 8, 1])
    assert len(net.parameters()) == 105
    assert f"{net([0.5, -1.0]).data:.4f}" == "-0.3319"
    toy_inputs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
    toy_targets = [1.0, -1.0, -1.0, 1.0]
    toy_net = MLP(rng, [3, 4, 4, 1])
    for step in range(40):
        preds = [toy_net(x) for x in toy_inputs]
        loss = sum((pr - t) ** 2 for pr, t in zip(preds, toy_targets)) * (1.0 / 4)
        for prm in toy_net.parameters():
            prm.grad = 0.0
        loss.backward()
        for prm in toy_net.parameters():
            prm.data -= 0.05 * prm.grad
    assert f"{loss.data:.4f}" == "0.0018"

    angles = np.linspace(0, np.pi, 50)
    upper = np.c_[np.cos(angles), np.sin(angles)]
    lower = np.c_[1 - np.cos(angles), 1 - np.sin(angles) - 0.5]
    X_moons = np.vstack([upper, lower]) + 0.15 * rng.normal(size=(100, 2))
    y_moons = np.r_[np.ones(50), -np.ones(50)]
    moons_net = MLP(rng, [2, 8, 8, 1])
    loss_history = []
    for step in range(150):
        preds = [moons_net(list(x)) for x in X_moons]
        loss = sum((pr - t) ** 2 for pr, t in zip(preds, y_moons)) * (1.0 / 100)
        loss_history.append(loss.data)
        for prm in moons_net.parameters():
            prm.grad = 0.0
        loss.backward()
        for prm in moons_net.parameters():
            prm.data -= 0.1 * prm.grad
    accuracy = np.mean([(pr.data > 0) == (t > 0) for pr, t in zip(preds, y_moons)])
    assert f"{loss.data:.4f}" == "0.1390" and f"{accuracy:.0%}" == "97%"
    worst_net, _, _ = gradient_check(
        lambda: sum((moons_net(list(x)) - t) ** 2 for x, t in zip(X_moons[:10], y_moons[:10])) * 0.1,
        moons_net.parameters()[:12])
    assert f"{worst_net:.1e}" == "3.8e-09"

    fig = new_figure("Backpropagation: record the graph going forward, walk it backwards",
                     "Each operation stores a closure with its local derivative; backward() visits the nodes "
                     "in reverse topological order and does  parent.grad += local · out.grad")
    gs = grid(fig, top=0.84, wspace=0.3)

    # ---- the graph of Example 1
    ax = fig.add_subplot(gs[0, 0])
    diagram_axes(ax, (-0.9, 8.6), (-1.3, 3.4), "L = (ab + c)²: data forward, grad backward")
    pos = {"a": (0, 2.3), "b": (0, 0.5), "p": (2.6, 1.4), "c": (2.6, -0.3), "u": (5.1, 0.55), "L": (7.6, 0.55)}
    nodes = {"a": a, "b": b, "p": p, "c": c, "u": u, "L": L}
    ops = {"p": "a·b", "u": "p + c", "L": "u²"}
    for name, (x, y) in pos.items():
        node = nodes[name]
        head = f"{name} = {ops[name]}" if name in ops else name
        box_node(ax, x, y, [(head, INK, "bold"), (f"data {node.data:+g}", INK2, "normal"),
                            (f"grad {node.grad:+g}", ORANGE, "bold")],
                 BLUE_LIGHT if name in ops else "#e8e7e2", w=1.6, h=1.05, fontsize=9.5)
    for src, dst, local in (("a", "p", "×b"), ("b", "p", "×a"), ("p", "u", "×1"), ("c", "u", "×1"),
                            ("u", "L", "×2u")):
        (x0, y0), (x1_, y1_) = pos[src], pos[dst]
        arrow(ax, (x0 + 0.84, y0), (x1_ - 0.84, y1_))
        dx = 0.0
        ax.text((x0 + x1_) / 2 + dx, (y0 + y1_) / 2 + (0.22 if y0 == y1_ else 0.0), local, ha="center", fontsize=9, color=ORANGE,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.5), zorder=5)
    ax.text(3.8, 3.2, "orange: local derivative each closure multiplies by", ha="center", fontsize=9.5,
            color=INK2)
    ax.text(3.8, -1.15, "dL/da = 2u·b = −2,  dL/db = 2u·a = 4,  dL/dc = 2u = 2", ha="center",
            fontsize=10, color=INK)

    # ---- gradient check of the tanh neuron
    ax = fig.add_subplot(gs[0, 1])
    names = ["w₁", "w₂", "b", "x₁", "x₂"]
    xs = np.arange(5)
    ax.bar(xs - 0.2, analytic, width=0.38, color=BLUE, zorder=2, label="engine (backward)")
    ax.bar(xs + 0.2, numeric, width=0.38, color=ORANGE, zorder=2, label="finite difference, h = 10⁻⁶")
    for k, v in enumerate(analytic):
        ax.text(k, v + (0.08 if v >= 0 else -0.08), f"{v:+.1f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=9.5)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(xs, names)
    ax.set_ylim(-2.1, 2.7)
    ax.set_ylabel("∂o/∂(leaf)")
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="lower left", fontsize=9)
    ax.set_title("Gradient check: o = tanh(w₁x₁ + w₂x₂ + b)")
    ax.text(0.98, 0.97, f"worst relative error\nneuron {worst_ex2:.1e}\nexample 1 {worst_ex1:.1e}\n"
                        f"all primitives {worst_messy:.1e}\ntrained net {worst_net:.1e}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK2)

    panel(fig.add_subplot(gs[0, 2]), "Why += and not =", [
        "A node used twice gets one contribution per",
        "path (the chain rule's sum over paths):",
        "",
        "y = a·a + a at a = 3:",
        "  product closure: a.grad += 3, then += 3",
        "  sum closure:      a.grad += 1",
        "  total dy/da = 7 = 2a + 1  ✓",
        "",
        "Assigning instead (=) keeps only one",
        "contribution: dy/da = 3, silently wrong.",
        "So grads accumulate, and must be zeroed",
        "before every backward pass.",
    ], fontsize=12, spacing=0.074)

    # ---- moons: loss curve
    ax = fig.add_subplot(gs[1, 0])
    ax.semilogy(np.arange(1, 151), loss_history, color=BLUE, linewidth=2.2)
    ax.annotate(f"step 150: {loss_history[-1]:.4f}", (150, loss_history[-1]), textcoords="offset points",
                xytext=(-110, 34), fontsize=10, arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.annotate(f"step 1: {loss_history[0]:.2f}", (1, loss_history[0]), textcoords="offset points",
                xytext=(14, -4), fontsize=10)
    ax.set_xlabel("gradient descent step (learning rate 0.1)")
    ax.set_ylabel("mean squared error (log scale)")
    ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 5], ["0.1", "0.2", "0.5", "1", "2", "5"])
    ax.set_ylim(0.1, 9)
    ax.grid(True, which="major")
    ax.grid(True)
    ax.set_title("Training [2, 8, 8, 1] tanh on two moons")

    # ---- moons: decision boundary
    ax = fig.add_subplot(gs[1, 1])
    gx, gy = np.meshgrid(np.linspace(-1.6, 2.6, 200), np.linspace(-1.2, 1.7, 150))
    out = moons_net.numpy_forward(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    ax.contourf(gx, gy, out, levels=np.linspace(-1.5, 1.5, 13), cmap=DIVERGING, alpha=0.75,
                extend="both")
    ax.contour(gx, gy, out, levels=[0.0], colors=INK, linewidths=2)
    ax.scatter(X_moons[y_moons > 0, 0], X_moons[y_moons > 0, 1], s=24, color=ORANGE, edgecolor=INK,
               linewidth=0.5, zorder=4, label="target +1")
    ax.scatter(X_moons[y_moons < 0, 0], X_moons[y_moons < 0, 1], s=24, color=BLUE, edgecolor=INK,
               linewidth=0.5, zorder=4, label="target −1")
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.legend(loc="lower left", fontsize=9, framealpha=0.85, frameon=True, edgecolor="none")
    ax.set_title(f"Learned boundary: {accuracy:.0%} training accuracy")

    panel(fig.add_subplot(gs[1, 2]), "From scalars to networks", [
        "Neuron = w·x + b, then tanh; Layer = neurons;",
        "MLP = layers. [2, 8, 8, 1] has 105 parameters.",
        "",
        "The training loop never needs the architecture:",
        "`forward → zero grads → backward → update`",
        "",
        "Only + · ** exp tanh relu need closures;",
        "− and ÷ are compositions of them.",
        "",
        "Tensors change only inside the closures:",
        "matmul gets transposes, broadcast bias a sum.",
        "That is PyTorch's autograd.",
    ], fontsize=12, spacing=0.074)
    save(fig, name="06_backpropagation_from_scratch.png")


# ================================================================ notebook 07
def sheet_07_softmax_cross_entropy():
    z = np.array([2.0, 1.0, 0.0])
    p = softmax(z)
    assert np.allclose(np.round(p, 4), [0.6652, 0.2447, 0.0900])
    ce = -np.log(p)
    assert f"{ce[0]:.4f}" == "0.4076" and f"{ce[2]:.4f}" == "2.4076"
    grad = p - np.array([0.0, 0.0, 1.0])
    h = 1e-5
    numeric = np.array([(-np.log(softmax(z + h * e)[2]) + np.log(softmax(z - h * e)[2])) / (2 * h)
                        for e in np.eye(3)])
    assert np.allclose(grad, numeric, atol=1e-8)
    for T, expected in ((0.5, [0.867, 0.117, 0.016]), (5.0, [0.402, 0.329, 0.269])):
        assert np.allclose(np.round(softmax(z / T), 3), expected)

    # replay the notebook's rng: the batch of 4.3, then the blobs of 4.4
    rng = np.random.default_rng(42)
    rng.normal(size=(6, 4))
    rng.integers(0, 4, size=6)
    centers = np.array([[0.0, 2.0], [-2.0, -1.0], [2.0, -1.0]])
    X_blobs = np.vstack([center + 0.8 * rng.normal(size=(60, 2)) for center in centers])
    y_blobs = np.repeat(np.arange(3), 60)
    Y_blobs = one_hot(y_blobs, 3)
    N = len(y_blobs)
    W = np.zeros((2, 3))
    b = np.zeros(3)
    loss_history = []
    for step in range(200):
        logits = X_blobs @ W + b
        probs = softmax(logits)
        loss_history.append(-np.log(probs[np.arange(N), y_blobs]).mean())
        grad_logits = (probs - Y_blobs) / N
        W -= 0.5 * (X_blobs.T @ grad_logits)
        b -= 0.5 * grad_logits.sum(axis=0)
    acc = np.mean(np.argmax(X_blobs @ W + b, axis=1) == y_blobs)
    assert f"{loss_history[0]:.4f}" == "1.0986" and f"{loss_history[-1]:.4f}" == "0.0591"
    assert f"{-N * loss_history[-1]:.1f}" == "-10.6" and f"{acc:.1%}" == "98.3%"

    fig = new_figure("Softmax makes logits a distribution; cross-entropy's gradient is p̂ − y",
                     "p̂ᵢ = exp(zᵢ) / Σⱼ exp(zⱼ),   loss ℓ = −log p̂_true (negative log-likelihood),   "
                     "∂ℓ/∂z = p̂ − y   (the log cancels the exp)")
    gs = grid(fig, top=0.84, wspace=0.32)

    # ---- softmax of (2, 1, 0)
    ax = fig.add_subplot(gs[0, 0])
    xs = np.arange(3)
    ax.bar(xs - 0.2, np.exp(z) / 10, width=0.38,
           color=MUTED, zorder=2, label="eᶻ / 10")
    ax.bar(xs + 0.2, p, width=0.38, color=BLUE, zorder=2, label="p̂ = eᶻ / Σ eᶻ")
    for k in range(3):
        ax.text(k - 0.2, np.exp(z[k]) / 10 + 0.015, f"{np.exp(z[k]):.3f}", ha="center", fontsize=9, color=INK2)
        ax.text(k + 0.2, p[k] + 0.015, f"{p[k]:.4f}", ha="center", fontsize=9.5, weight="bold")
    ax.set_xticks(xs, [f"class {k}\nz = {z[k]:.0f}" for k in range(3)])
    ax.set_ylim(0, 0.95)
    ax.set_ylabel("value")
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper right", fontsize=9.5)
    ax.set_title(f"softmax(2, 1, 0): total Σ eᶻ = {np.exp(z).sum():.3f}")

    # ---- temperature
    ax = fig.add_subplot(gs[0, 1])
    temps = np.logspace(-1, 2, 300)
    curves = np.array([softmax(z / T) for T in temps])
    for k in range(3):
        ax.semilogx(temps, curves[:, k], color=CLASS_COLORS[k], linewidth=2.2, label=f"p̂ of class {k} (z = {z[k]:.0f})")
    ax.axhline(1 / 3, color=MUTED, linestyle=":", linewidth=1.2)
    ax.text(70, 1 / 3 + 0.03, "uniform 1/3", ha="right", fontsize=9, color=INK2)
    for T in (0.5, 1.0, 5.0):
        pt = softmax(z / T)
        ax.plot([T] * 3, pt, "o", color=INK, markersize=4, zorder=5)
        ax.text(T * (0.93 if T == 0.5 else 1.07 if T == 1.0 else 1.0), 1.04, f"T = {T:g}", fontsize=9, color=INK2,
                ha={0.5: "right", 1.0: "left"}.get(T, "center"))
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("temperature T  (softmax(z / T), log scale)")
    ax.set_ylabel("probability")
    ax.grid(True, which="major")
    ax.legend(loc="center right", fontsize=9, bbox_to_anchor=(1.0, 0.62))
    ax.set_title("Temperature: argmax (T → 0) to uniform (T → ∞)")

    # ---- the gradient p - y
    ax = fig.add_subplot(gs[0, 2])
    colors = [ORANGE if v < 0 else BLUE for v in grad]
    ax.bar(xs, grad, width=0.55, color=colors, zorder=2)
    ax.plot(xs, numeric, "D", color=INK, markersize=6, zorder=3, label="finite difference")
    for k, v in enumerate(grad):
        ax.text(k + 0.32, v / 2, f"{v:+.4f}", ha="left", va="center", fontsize=10)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(xs, ["z₀", "z₁", "z₂ (true)"])
    ax.set_xlim(-0.6, 2.95)
    ax.set_ylim(-1.1, 0.9)
    ax.set_ylabel("∂ℓ / ∂z")
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper right", fontsize=9.5)
    ax.set_title("Gradient p̂ − y for true class 2 (sums to 0)")

    # ---- CE vs MSE gradient
    ax = fig.add_subplot(gs[1, 0])
    zz = np.linspace(-8, 8, 400)
    s = sigmoid(zz)
    ax.plot(zz, s - 1, color=BLUE, linewidth=2.2, label="cross-entropy: σ(z) − 1")
    ax.plot(zz, 2 * (s - 1) * s * (1 - s), color=ORANGE, linewidth=2.2, linestyle="--",
            label="squared error: 2(σ − 1)σ(1 − σ)")
    ax.annotate("confidently wrong:\nCE still pushes ≈ −1,\nMSE gradient ≈ 0", xy=(-6, -0.02),
                xytext=(-7.6, -0.62), fontsize=9.5, arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.set_xlabel("logit z  (binary case, true label y = 1)")
    ax.set_ylabel("∂loss / ∂z")
    ax.set_ylim(-1.1, 0.2)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=9.5)
    ax.set_title("Why cross-entropy: no vanishing gradient")

    # ---- softmax regression on the blobs
    ax = fig.add_subplot(gs[1, 1])
    gx, gy = np.meshgrid(np.linspace(-5, 5, 300), np.linspace(-4.5, 5, 300))
    grid_logits = np.c_[gx.ravel(), gy.ravel()] @ W + b
    class_regions(ax, gx, gy, np.argmax(grid_logits, axis=1).reshape(gx.shape))
    class_points(ax, X_blobs, y_blobs, s=18)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.85, frameon=True, edgecolor="none",
              handletextpad=0.2, borderpad=0.3)
    ax.set_title(f"Softmax regression: {acc:.1%} train accuracy")

    panel(fig.add_subplot(gs[1, 2]), "The loss is a log-likelihood", [
        "Mean cross-entropy = −(1/N) log Π p̂_true:",
        "minimizing it is maximum likelihood.",
        "",
        "Blobs, 180 labels, 200 steps, lr 0.5:",
        f"  loss  {loss_history[0]:.4f} (= ln 3)  →  {loss_history[-1]:.4f}",
        f"  log-likelihood  {-N * loss_history[0]:.1f}  →  {-N * loss_history[-1]:.1f}",
        f"  perplexity  {np.exp(loss_history[0]):.3f}  →  {np.exp(loss_history[-1]):.3f}",
        "",
        "Stable: softmax(z − max z); log p̂ via",
        "zᵢ − logsumexp(z), never log(softmax).",
        "Two classes: softmax = σ(z₁ − z₂).",
    ], fontsize=12, spacing=0.078)
    save(fig, name="07_softmax_and_cross_entropy.png")


# ================================================================ notebook 08
def sheet_08_tiny_network():
    rng = np.random.default_rng(42)
    X = np.zeros((300, 2))
    y = np.zeros(300, dtype=int)
    for k in range(3):
        idx = range(100 * k, 100 * (k + 1))
        radius = np.linspace(0.0, 1.0, 100)
        angle = np.linspace(k * 4, (k + 1) * 4, 100) + rng.normal(scale=0.2, size=100)
        X[idx] = np.c_[radius * np.sin(angle), radius * np.cos(angle)]
        y[idx] = k
    order = rng.permutation(300)
    X, y = X[order], y[order]
    X_train, y_train, X_test, y_test = X[:240], y[:240], X[240:], y[240:]

    def init_params(seed=0):
        r = np.random.default_rng(seed)
        return {"W1": r.normal(size=(2, 64)) * np.sqrt(2.0 / 2), "b1": np.zeros(64),
                "W2": r.normal(size=(64, 3)) * np.sqrt(2.0 / 64), "b2": np.zeros(3)}

    def forward(params, Xb):
        Z1 = Xb @ params["W1"] + params["b1"]
        A1 = np.maximum(0.0, Z1)
        probs = softmax(A1 @ params["W2"] + params["b2"])
        return probs, {"X": Xb, "Z1": Z1, "A1": A1}

    def cross_entropy(probs, labels):
        return -np.log(probs[np.arange(len(labels)), labels] + 1e-12).mean()

    def backward(params, cache, probs, labels):
        dZ2 = (probs - one_hot(labels, 3)) / len(labels)
        dA1 = dZ2 @ params["W2"].T
        dZ1 = dA1 * (cache["Z1"] > 0)
        return {"W1": cache["X"].T @ dZ1, "b1": dZ1.sum(axis=0),
                "W2": cache["A1"].T @ dZ2, "b2": dZ2.sum(axis=0)}

    def accuracy(params, Xb, labels):
        return np.mean(forward(params, Xb)[0].argmax(axis=1) == labels)

    def train(params, epochs):
        history = {"loss": [], "train_acc": [], "test_acc": []}
        for epoch in range(epochs):
            perm = rng.permutation(240)
            for start in range(0, 240, 32):
                batch = perm[start:start + 32]
                probs, cache = forward(params, X_train[batch])
                grads = backward(params, cache, probs, y_train[batch])
                for name in params:
                    params[name] -= 0.5 * grads[name]
            history["loss"].append(cross_entropy(forward(params, X_train)[0], y_train))
            history["train_acc"].append(accuracy(params, X_train, y_train))
            history["test_acc"].append(accuracy(params, X_test, y_test))
        return history

    params = init_params()
    loss0 = cross_entropy(forward(params, X_train)[0], y_train)
    assert f"{loss0:.4f}" == "1.0864"
    # gradient check on the first 8 training samples
    Xc, yc = X_train[:8], y_train[:8]
    probs, cache = forward(params, Xc)
    analytic = backward(params, cache, probs, yc)
    rel = {}
    for name, prm in params.items():
        g = np.zeros_like(prm)
        it = np.nditer(prm, flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            orig = prm[idx]
            prm[idx] = orig + 1e-5
            lp = cross_entropy(forward(params, Xc)[0], yc)
            prm[idx] = orig - 1e-5
            lm = cross_entropy(forward(params, Xc)[0], yc)
            prm[idx] = orig
            g[idx] = (lp - lm) / 2e-5
        rel[name] = np.abs(analytic[name] - g).max() / (np.abs(analytic[name]).max() + np.abs(g).max() + 1e-12)
    assert f"{rel['W1']:.1e}" == "2.1e-10" and f"{rel['W2']:.1e}" == "5.6e-11"

    params = init_params()
    history = train(params, 300)
    assert f"{history['loss'][0]:.4f}" == "0.7001" and f"{history['loss'][-1]:.4f}" == "0.0586"
    assert f"{history['train_acc'][-1]:.1%}" == "97.9%" and f"{history['test_acc'][-1]:.1%}" == "100.0%"
    zero_params = {name: np.zeros_like(prm) for name, prm in init_params().items()}
    zero_history = train(zero_params, 50)
    assert f"{zero_history['loss'][-1]:.4f}" == "1.1011"

    fig = new_figure("A tiny network: Linear → ReLU → Linear → softmax, backprop by hand",
                     "Forward  Z₁ = XW₁ + b₁,  A₁ = max(0, Z₁),  P̂ = softmax(A₁W₂ + b₂);   "
                     "backward starts from dZ₂ = (P̂ − Y)/N and repeats  dW = Xᵀ dZ,  dX = dZ Wᵀ")
    gs = grid(fig, top=0.84, wspace=0.3)

    panel(fig.add_subplot(gs[0, 0]), "The backward pass, seven lines", [
        r"$dZ_2 = (\hat{P} - Y)/N$          (notebook 07)",
        r"$dW_2 = A_1^\top dZ_2,\quad db_2 = \Sigma_{rows}\, dZ_2$",
        r"$dA_1 = dZ_2\, W_2^\top$",
        r"$dZ_1 = dA_1 \odot [Z_1 > 0]$       (ReLU mask)",
        r"$dW_1 = X^\top dZ_1,\quad db_1 = \Sigma_{rows}\, dZ_1$",
        "",
        "[2, 64, 3]: 2·64 + 64 + 64·3 + 3 = 387 params,",
        "He init W ~ N(0, 2 / fan-in), zero biases.",
        f"Gradient check: max rel. error W₁ {rel['W1']:.1e},",
        f"W₂ {rel['W2']:.1e}  (vs finite differences).",
    ], fontsize=12, spacing=0.088)

    ax = fig.add_subplot(gs[0, 1])
    epochs = np.arange(1, 301)
    ax.semilogy(epochs, history["loss"], color=BLUE, linewidth=2.2, label="He initialization")
    ax.semilogy(np.arange(1, 51), zero_history["loss"], color=ORANGE, linewidth=2.2, linestyle="--",
                label="all-zero weights (never breaks symmetry)")
    ax.axhline(np.log(3), color=MUTED, linestyle=":", linewidth=1.2)
    ax.text(300, np.log(3) * 1.12, "ln 3: uniform guessing", ha="right", fontsize=9, color=INK2)
    ax.annotate(f"epoch 300: {history['loss'][-1]:.4f}", (300, history["loss"][-1]), textcoords="offset points",
                xytext=(-70, 75), fontsize=10, arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.set_ylim(0.03, 2.2)
    ax.set_xlabel("epoch (mini-batches of 32, learning rate 0.5)")
    ax.set_ylabel("training cross-entropy (log scale)")
    ax.grid(True, which="major")
    ax.legend(loc="lower left", fontsize=9.5)
    ax.set_title("Loss on the spirals")

    ax = fig.add_subplot(gs[0, 2])
    ax.plot(epochs, history["train_acc"], color=BLUE, linewidth=2.2, label="training (240 points)")
    ax.plot(epochs, history["test_acc"], color=AQUA, linewidth=2.0, linestyle="--", label="held-out test (60)")
    ax.set_ylim(0.3, 1.04)
    ax.set_xlabel("epoch")
    ax.set_ylabel("fraction correct")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=9.5)
    ax.set_title(f"Accuracy: {history['train_acc'][-1]:.1%} train, {history['test_acc'][-1]:.0%} test")

    gx, gy = np.meshgrid(np.linspace(-1.3, 1.3, 300), np.linspace(-1.3, 1.3, 300))
    grid_class = forward(params, np.c_[gx.ravel(), gy.ravel()])[0].argmax(axis=1).reshape(gx.shape)

    ax = fig.add_subplot(gs[1, 0])
    class_regions(ax, gx, gy, grid_class)
    class_points(ax, X_train, y_train, s=14, labels=False)
    ax.set_aspect("equal")
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_title("Decision regions after 300 epochs")

    ax = fig.add_subplot(gs[1, 1])
    W1, b1 = params["W1"], params["b1"]
    ts = np.linspace(-1.3, 1.3, 2)
    for j in range(64):
        wx, wy = W1[:, j]
        if abs(wy) > abs(wx):
            ax.plot(ts, -(wx * ts + b1[j]) / wy, color=BLUE, linewidth=0.8, alpha=0.55)
        else:
            ax.plot(-(wy * ts + b1[j]) / wx, ts, color=BLUE, linewidth=0.8, alpha=0.55)
    ax.contour(gx, gy, grid_class, levels=[0.5, 1.5], colors=ORANGE, linewidths=2.2)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_title("64 hidden units = 64 folds (blue),\nboundary built from their pieces (orange)", fontsize=12)

    ax = fig.add_subplot(gs[1, 2])
    _, cache_all = forward(params, X_train)
    logits = cache_all["A1"] @ params["W2"] + params["b2"]
    u = logits[:, 0] - logits[:, 2]
    v = logits[:, 1] - logits[:, 2]
    limit = 1.1 * max(np.abs(u).max(), np.abs(v).max())
    for k, color in enumerate(CLASS_COLORS):
        ax.scatter(u[y_train == k], v[y_train == k], s=16, color=color, edgecolor=INK, linewidth=0.4,
                   zorder=3, label=f"class {k}")
    ax.plot([0, limit], [0, limit], color=INK, linewidth=1.4)
    ax.plot([0, 0], [-limit, 0], color=INK, linewidth=1.4)
    ax.plot([-limit, 0], [0, 0], color=INK, linewidth=1.4)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_xlabel("u = z₀ − z₂")
    ax.set_ylabel("v = z₁ − z₂")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("Hidden space through W₂: spirals\nunfolded into three linear wedges", fontsize=12)
    save(fig, name="08_tiny_neural_network_in_numpy.png")


# ================================================================ notebook 09
def cross_correlate_1d(x, w, padding=0, stride=1):
    x = np.pad(np.asarray(x, dtype=float), padding)
    w = np.asarray(w, dtype=float)
    n_out = (len(x) - len(w)) // stride + 1
    return np.array([x[i * stride: i * stride + len(w)] @ w for i in range(n_out)])


def cross_correlate_2d(image, kernel, padding=0):
    image = np.pad(np.asarray(image, dtype=float), padding)
    kh, kw = kernel.shape
    H, W = image.shape[0] - kh + 1, image.shape[1] - kw + 1
    out = np.zeros((H, W))
    for u in range(kh):
        for v in range(kw):
            out += kernel[u, v] * image[u:u + H, v:v + W]
    return out


def sheet_09_convolution():
    assert cross_correlate_1d([1, 2, 3, 4], [1, 0, -1]).tolist() == [-2, -2]
    assert cross_correlate_1d([1, 2, 3, 4], [1, 0, -1], padding=1).tolist() == [-2, -2, -2, 3]

    rng = np.random.default_rng(42)
    rng.normal(size=(40, 40))                     # test_image of 4.2
    rng.normal(size=(5, 5))                       # test_kernel of 4.2
    size = 64
    yy, xx = np.mgrid[0:size, 0:size]
    image = 0.15 + 0.3 * (xx + yy) / (2 * size)
    image[12:30, 10:28] = 0.9
    image[(xx - 44) ** 2 + (yy - 42) ** 2 < 12 ** 2] = 0.75
    image += 0.02 * rng.normal(size=image.shape)
    image = np.clip(image, 0, 1)
    sobel_x = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
    sobel_y = sobel_x.T
    fx = cross_correlate_2d(image, sobel_x, padding=1)
    fy = cross_correlate_2d(image, sobel_y, padding=1)
    assert f"{fx.min():+.2f}" == "-2.74" and f"{fx.max():+.2f}" == "+2.96"
    assert f"{fy.min():+.2f}" == "-2.72" and f"{fy.max():+.2f}" == "+2.84"
    rng.normal(size=50)
    rng.normal(size=20)
    rng.normal(size=2 ** 16)
    for k in (3, 15, 63, 255, 1023, 4095):
        rng.normal(size=k)
    true_filter = np.array([0.5, -1.0, 0.25])
    signals = rng.normal(size=(64, 40))
    targets = np.array([cross_correlate_1d(x, true_filter) for x in signals])
    w = np.zeros(3)
    learned_path = [w.copy()]
    for step in range(200):
        outputs = np.array([cross_correlate_1d(x, w) for x in signals])
        residual = outputs - targets
        upstream = 2 * residual / residual.size
        w = w - 0.5 * sum(cross_correlate_1d(x, uu) for x, uu in zip(signals, upstream))
        learned_path.append(w.copy())
    assert np.allclose(np.round(w, 4), true_filter)

    sizes = [(28, 5, 0, 1), (28, 5, 2, 1), (28, 5, 2, 2), (32, 3, 0, 2)]
    out_sizes = [(n + 2 * p - k) // s + 1 for n, k, p, s in sizes]
    assert out_sizes == [24, 28, 14, 15]
    for (n, k, p, s), o in zip(sizes, out_sizes):
        assert len(cross_correlate_1d(np.ones(n), np.ones(k), padding=p, stride=s)) == o
    n_conv, n_dense = 3 * 3 * 3 * 16 + 16, 784 * 784 + 784
    assert (n_conv, n_dense, round(n_dense / n_conv)) == (448, 615440, 1374)

    fig = new_figure("Convolution: one small kernel, slid along the input, a dot product at every position",
                     "(x ⋆ w)[i] = Σⱼ x[i + j] w[j]   (2-D: Σᵤ Σᵥ I[i+u, j+v] K[u, v]);   "
                     "output size n_out = ⌊(n + 2p − k) / s⌋ + 1")
    gs = grid(fig, top=0.84, wspace=0.3)

    # ---- 1-D sliding window
    ax = fig.add_subplot(gs[0, 0])
    step_signal = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 0], dtype=float)
    edge = np.array([1.0, 0.0, -1.0])
    response = cross_correlate_1d(step_signal, edge)
    pos = 2
    ax.bar(np.arange(10), step_signal, width=0.8, color="#e8e7e2", edgecolor=MUTED, zorder=2, label="signal x")
    ax.bar(np.arange(pos, pos + 3), step_signal[pos:pos + 3], width=0.8, color=BLUE_LIGHT, edgecolor=BLUE,
           linewidth=1.5, zorder=3, label="window under w")
    ax.add_patch(Rectangle((pos - 0.5, -0.08), 3, 1.18, fill=False, edgecolor=BLUE, linewidth=1.4,
                           linestyle="--", zorder=4))
    ax.plot(np.arange(10), np.zeros(10), color=MUTED, linewidth=0.8)
    ax.stem(np.arange(len(response)) + 1, response, linefmt=ORANGE, markerfmt="o", basefmt=" ",
            label="output (centred)")
    for j, wj in enumerate(edge):
        ax.text(pos + j, 1.45, f"{wj:+.0f}", ha="center", fontsize=11, color=BLUE, weight="bold")
    ax.text(pos + 1, 1.75, "w = (1, 0, −1)", ha="center", fontsize=10, color=BLUE)
    ax.annotate(f"window · w = {response[pos]:+.0f}", (pos + 1, response[pos]), textcoords="offset points",
                xytext=(60, -10), fontsize=10, color=ORANGE, arrowprops=dict(arrowstyle="->", color=ORANGE))
    ax.set_ylim(-1.4, 2.0)
    ax.set_xticks(range(10))
    ax.set_xlabel("index")
    ax.grid(axis="y", zorder=0)
    ax.legend(loc="upper right", fontsize=8.5, ncol=1)
    ax.set_title("1-D: left minus right, −1 at the rise, +1 at the fall")

    # ---- image and kernel
    sub = gs[0, 1].subgridspec(1, 2, width_ratios=[1.7, 1], wspace=0.12)
    ax = fig.add_subplot(sub[0, 0])
    ax.imshow(image, cmap=GRAY, vmin=0, vmax=1)
    ax.add_patch(Rectangle((8.5, 18.5), 3, 3, fill=False, edgecolor=ORANGE, linewidth=2))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Input 64 × 64\n(3 × 3 window in orange)", fontsize=11.5)
    ax = fig.add_subplot(sub[0, 1])
    matrix_table(ax, sobel_x, "Sobel x kernel", fontsize=11)
    ax.text(1.5, 3.7, "same 9 weights\nat every position", ha="center", va="top", fontsize=9.5, color=INK2)

    # ---- feature maps
    sub = gs[0, 2].subgridspec(1, 2, wspace=0.1)
    limit = max(np.abs(fx).max(), np.abs(fy).max())
    for k, (fmap, name) in enumerate(((fx, "Sobel x feature map\n(vertical edges)"), (fy, "Sobel y feature map\n(horizontal edges)"))):
        ax = fig.add_subplot(sub[0, k])
        ax.imshow(fmap, cmap=DIVERGING, vmin=-limit, vmax=limit)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name, fontsize=11)
        ax.set_xlabel(f"range [{fmap.min():+.2f}, {fmap.max():+.2f}]", fontsize=9.5)

    # ---- frequency masks
    ax = fig.add_subplot(gs[1, 0])
    freqs = np.fft.rfftfreq(512)
    for (name, kernel), color, ls in zip(
            (("box blur (1, 1, 1)/3", np.ones(3) / 3), ("Gaussian blur (1, 2, 1)/4", np.array([1, 2, 1]) / 4),
             ("edge (1, 0, −1)", np.array([1.0, 0.0, -1.0]))), (MUTED, BLUE, ORANGE), ("--", "-", "-")):
        ax.plot(freqs, np.abs(np.fft.rfft(kernel, 512)), color=color, linewidth=2.2, linestyle=ls, label=name)
    ax.set_xlabel("frequency (cycles per sample)")
    ax.set_ylabel("|FFT of the kernel|")
    ax.set_ylim(0, 2.9)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9.5)
    ax.set_title("Filters are frequency masks: F(x ∗ w) = F(x)·F(w)", fontsize=12.5)

    # ---- Toeplitz matrix
    ax = fig.add_subplot(gs[1, 1])
    T = np.zeros((10, 12))
    for i in range(10):
        T[i, i:i + 3] = true_filter
    x_probe = np.arange(12.0)
    assert np.allclose(T @ x_probe, cross_correlate_1d(x_probe, true_filter))
    ax.pcolormesh(np.arange(13), np.arange(11), T, cmap=DIVERGING, vmin=-1, vmax=1, edgecolors=SURFACE,
                  linewidth=1.5)
    for i in range(10):
        for j in range(i, i + 3):
            ax.text(j + 0.5, i + 0.5, f"{T[i, j]:g}", ha="center", va="center", fontsize=8,
                    color="white" if abs(T[i, j]) > 0.6 else INK)
    ax.set_xlim(0, 12)
    ax.set_ylim(10, 0)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(12) + 0.5, range(12), fontsize=8.5)
    ax.set_yticks(np.arange(10) + 0.5, range(10), fontsize=8.5)
    ax.tick_params(length=0)
    no_spines(ax)
    ax.set_xlabel("input index")
    ax.set_ylabel("output index")
    ax.set_title("As a matrix: 120 entries, only 3 distinct weights", fontsize=12.5)

    panel(fig.add_subplot(gs[1, 2]), "Sizes, sharing, learning", [
        "n_out = ⌊(n + 2p − k)/s⌋ + 1:",
        f"  n 28, k 5:  p 0 → {out_sizes[0]},  p 2 → {out_sizes[1]},  p 2, s 2 → {out_sizes[2]}",
        f"  n 32, k 3, p 0, s 2 → {out_sizes[3]}",
        "",
        f"3×3 conv, 3 → 16 channels: {n_conv} parameters;",
        f"dense 784 → 784: {n_dense:,} ({n_dense / n_conv:,.0f}× more).",
        "",
        "Backprop: the kernel gradient is the input",
        "cross-correlated with the upstream gradient.",
        "From w = 0, 200 steps recover the hidden",
        f"filter ({w[0]:.2f}, {w[1]:.2f}, {w[2]:.2f}) exactly.",
    ], fontsize=12, spacing=0.078)
    save(fig, name="09_convolution.png")


# ================================================================ notebook 10
def attention(Q, K, V, mask=None):
    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    weights = softmax(scores)
    return weights @ V, weights


def positional_encoding(n_positions, d_model):
    positions = np.arange(n_positions)[:, None]
    dims = np.arange(0, d_model, 2)[None, :]
    rates = 1.0 / 10000 ** (dims / d_model)
    P = np.zeros((n_positions, d_model))
    P[:, 0::2] = np.sin(positions * rates)
    P[:, 1::2] = np.cos(positions * rates)
    return P


def sheet_10_attention():
    X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    W_V = np.array([[1.0, 2.0], [0.0, 1.0]])
    Q, K, V = X, X, X @ W_V
    S = Q @ K.T / np.sqrt(2)
    O, A = attention(Q, K, V)
    assert np.allclose(np.round(A, 3), [[0.401, 0.198, 0.401], [0.198, 0.401, 0.401], [0.248, 0.248, 0.503]])
    # the notebook's Example 1 quotes the exact row 3 (0.752, 2.255); the three-decimal weights alone would give (0.751, 2.253)
    assert np.allclose(O[[0, 2]], [[0.802, 2.203], [0.752, 2.255]], atol=3e-3)
    causal3 = np.tril(np.ones((3, 3), dtype=bool))
    _, A_masked = attention(Q, K, V, mask=causal3)
    assert np.allclose(np.round(A_masked, 3), [[1, 0, 0], [0.330, 0.670, 0], [0.248, 0.248, 0.503]])

    words = ["the", "cat", "sat", "on", "the", "mat"]
    vocab = sorted(set(words))
    X_words = np.array([np.eye(len(vocab))[vocab.index(w)] for w in words])
    causal6 = np.tril(np.ones((6, 6), dtype=bool))
    _, A_words = attention(X_words * 3.0, X_words * 3.0, X_words, mask=causal6)
    assert A_words[0, 0] == 1.0 and np.isclose(A_words[4, 0], A_words[4, 4])

    # replay the notebook's rng up to section 5.2
    rng = np.random.default_rng(42)
    for d_k in (4, 16, 64, 256, 1024):
        rng.normal(size=(32, d_k))
        rng.normal(size=(32, d_k))
    rng.normal(size=(6, 8))
    for _ in range(4):
        rng.normal(size=(8, 8))
    rng.normal(size=(7, 16))
    rng.normal(size=(7, 16))
    rng.normal(size=(4, 16))
    rng.normal(size=(10, 32))
    Q_s, K_s = rng.normal(size=(32, 64)), rng.normal(size=(32, 64))
    base = Q_s @ K_s.T / 8.0
    factors = np.logspace(-1, 1.5, 60)

    def entropy_rows(weights):
        return -(weights * np.log(weights + 1e-12)).sum(axis=1)

    max_weight = np.array([softmax(base * f).max(axis=1).mean() for f in factors])
    entropy = np.array([entropy_rows(softmax(base * f)).mean() for f in factors])
    at1, at8 = softmax(base).max(axis=1).mean(), softmax(base * 8).max(axis=1).mean()

    P = positional_encoding(100, 64)
    assert np.isclose(np.linalg.norm(P[7]), np.sqrt(32))

    fig = new_figure("Attention: a soft dictionary lookup, softmax(QKᵀ/√dₖ) V",
                     "Q = XW_Q, K = XW_K, V = XW_V;   scores S = QKᵀ/√dₖ;   weights A = softmax of each row;   "
                     "output O = AV, a weighted average of the values")
    gs = grid(fig, top=0.79, wspace=0.32)

    panel(fig.add_subplot(gs[0, 0]), "Example 1 by hand", [
        "X rows (1, 0), (0, 1), (1, 1);  W_Q = W_K = I,",
        "so Q = K = X;  V = X·W_V has rows",
        f"v₁ = ({V[0, 0]:g}, {V[0, 1]:g}),  v₂ = ({V[1, 0]:g}, {V[1, 1]:g}),  v₃ = ({V[2, 0]:g}, {V[2, 1]:g}).",
        "",
        f"Row 3 of S = QKᵀ/√2: ({S[2, 0]:.3f}, {S[2, 1]:.3f}, {S[2, 2]:.3f})",
        f"softmax → A₃ = ({A[2, 0]:.3f}, {A[2, 1]:.3f}, {A[2, 2]:.3f})",
        f"O₃ = Σⱼ A₃ⱼ vⱼ = ({O[2, 0]:.3f}, {O[2, 1]:.3f})",
        "",
        "Every row of A sums to 1: output i is the",
        "expected value of v under row i of A.",
        "h heads of size d/h: 4d² parameters.",
    ], fontsize=12, spacing=0.078)

    ax = fig.add_subplot(gs[0, 1])
    heat(ax, A, ["q₁", "q₂", "q₃"], ["k₁", "k₂", "k₃"], "Weights A = softmax(S), row by row",
         "query (attending token)", "key (attended-to token)", vmax=1.0, highlight_rows=[2],
         labels=[[f"{v:.3f}" for v in row] for row in A], fontsize=12)

    ax = fig.add_subplot(gs[0, 2])
    tri = np.vstack([V, V[:1]])
    ax.fill(V[:, 0], V[:, 1], color=BLUE_LIGHT, alpha=0.5, zorder=1)
    ax.plot(tri[:, 0], tri[:, 1], color=BLUE, linewidth=1.2, zorder=2)
    for j in range(3):
        ax.plot(*V[j], "o", color=BLUE, markersize=9, zorder=3)
        ax.annotate(f"v{'₁₂₃'[j]}", V[j], textcoords="offset points", xytext=[(10, -4), (-22, 2), (10, -2)][j],
                    fontsize=11, color=BLUE, weight="bold")
    for i in range(3):
        ax.plot(*O[i], "D", color=ORANGE, markersize=8, markeredgecolor=INK, zorder=4)
        ax.annotate(f"o{'₁₂₃'[i]}", O[i], textcoords="offset points",
                    xytext=[(4, -18), (-24, -4), (-24, 6)][i], fontsize=11, color=ORANGE, weight="bold")
    ax.set_xlim(-0.25, 1.35)
    ax.set_ylim(0.8, 3.2)
    ax.set_xlabel("value dimension 1")
    ax.set_ylabel("value dimension 2")
    ax.grid(True)
    ax.set_title("Outputs O = AV lie inside the values' triangle")

    ax = fig.add_subplot(gs[1, 0])
    labels = [[f"{v:.2f}" if v > 0.005 else "0" for v in row] for row in A_words]
    heat(ax, A_words, words, words, "Causal mask: −∞ above the diagonal → 0", "query", "key", vmax=1.0,
         labels=labels, fontsize=10)

    ax = fig.add_subplot(gs[1, 1])
    ax.semilogx(factors, max_weight, color=ORANGE, linewidth=2.2, label="largest weight")
    ax.semilogx(factors, entropy / np.log(32), color=BLUE, linewidth=2.2, linestyle="-.",
                label="entropy / ln 32")
    ax.axvline(1, color=MUTED, linestyle=":", linewidth=1.3)
    ax.axvline(8, color=MUTED, linestyle="--", linewidth=1.3)
    ax.text(1.08, 0.04, f"scaled by 1/√dₖ\nmax weight {at1:.2f}", fontsize=9, color=INK2)
    ax.text(8.6, 0.42, f"unscaled\n(× √64 = 8)\nmax {at8:.2f}", fontsize=9, color=INK2)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("multiplier on the scaled scores (dₖ = 64, 32 tokens)")
    ax.set_ylabel("mean over rows (1 = one-hot / uniform)")
    ax.grid(True, which="major")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.36), fontsize=9, frameon=True, facecolor=SURFACE,
              edgecolor="none", framealpha=1)
    ax.set_title("Why divide by √dₖ: big scores collapse the softmax", fontsize=12.5)

    ax = fig.add_subplot(gs[1, 2])
    image = ax.imshow(P, aspect="auto", cmap=DIVERGING, vmin=-1, vmax=1)
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, ticks=[-1, 0, 1])
    cbar.outline.set_visible(False)
    ax.set_xlabel("dimension (sin/cos pairs, slower to the right)")
    ax.set_ylabel("position")
    no_spines(ax)
    ax.set_title("Positional encoding: order written in sinusoids", fontsize=12.5)
    save(fig, name="10_attention.png")


if __name__ == "__main__":
    sheet_06_backpropagation()
    sheet_07_softmax_cross_entropy()
    sheet_08_tiny_network()
    sheet_09_convolution()
    sheet_10_attention()
