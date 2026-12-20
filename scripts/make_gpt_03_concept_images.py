#!/usr/bin/env python3
"""Concept sheet for 01_gpt/03_make_it_deep.ipynb.

Recomputes every number on the sheet from the notebook's data, seeds and hyperparameters (XOR from
hand-picked gates and from 20 random starts, notebook 02's spiral with one neuron and a 2-32-1 ReLU
network, linear regions of random ReLU networks, the tent map, and a 20-block sigmoid network in
four variants: gradient norms at initialization and training) and checks them against the values
the notebook prints. Everything runs on the CPU in numpy with fixed seeds; trained quantities are
still compared with a tolerance, since BLAS differences between numpy versions can move late digits.
The values are the NOTEBOOK constants below, copied into this script because committed notebooks
carry no outputs: update them when the notebook's printed numbers change.

Writes 01_gpt/img/03_make_it_deep.png. Takes well under a minute.

Run from anywhere:  python scripts/make_gpt_03_concept_images.py
"""
import numpy as np

from viz_style import (REPO, INK, INK2, MUTED, BLUE, BLUE_LIGHT, ORANGE, AQUA, new_figure, grid, panel)
from viz_style import save as _save

GPT = REPO / "01_gpt"

# Values printed by the notebook (Anaconda, numpy 1.26, CPU).
NOTEBOOK = {
    "xor_solved_2": 17, "xor_solved_3": 20,
    "line_loss": 0.399, "line_train_acc": 0.695, "line_test_acc": 0.690,
    "wide_loss": 0.029, "wide_train_acc": 0.995, "wide_test_acc": 0.990,
    "regions_2-24-1": 209.5, "regions_2-12-12-1": 196.4, "regions_2-8-8-8-1": 149.5,
    "regions_2-6-6-6-6-1": 115.5, "regions_2-4-4-4-4-4-4-1": 48.5,
    "ratio_plain": 4.55e-12, "ratio_norm": 1.08, "ratio_residual": 0.263, "ratio_residual + norm": 1.26,
    "deep_loss_plain": 0.693, "deep_loss_norm": 0.012, "deep_loss_residual": 0.049, "deep_loss_residual + norm": 0.023,
    "deep_test_plain": 0.445, "deep_test_norm": 0.990, "deep_test_residual": 0.980, "deep_test_residual + norm": 0.980,
}
TOLERANCE = {"acc": 0.02, "loss": 0.02, "regions": 3.0, "log_ratio": 0.3}


def close(name, value, kind):
    expected = NOTEBOOK[name]
    if kind == "exact":
        assert value == expected, f"{name}: computed {value}, notebook {expected}"
    elif kind == "log_ratio":
        assert abs(np.log10(value) - np.log10(expected)) <= TOLERANCE[kind], f"{name}: computed {value:.3g}, notebook {expected:.3g}"
    else:
        assert abs(value - expected) <= TOLERANCE[kind], f"{name}: computed {value:.4f}, notebook {expected:.4f}"


# ================================================================ the notebook's code
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def relu(z):
    return np.maximum(0.0, z)


ACTIVATIONS = {"sigmoid": (sigmoid, lambda Z, A: A * (1.0 - A)),
               "relu": (relu, lambda Z, A: (Z > 0).astype(float))}


def bce_loss(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def init_mlp(sizes, activation, seed=0):
    r = np.random.default_rng(seed)
    layers = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        scale = np.sqrt(2.0 / n_in) if activation == "relu" else np.sqrt(1.0 / n_in)
        layers.append({"W": r.normal(size=(n_in, n_out)) * scale, "b": np.zeros(n_out)})
    return layers


def forward_mlp(layers, X, activation):
    f = ACTIVATIONS[activation][0]
    A = X
    cache = [(None, X)]
    for i, layer in enumerate(layers):
        Z = A @ layer["W"] + layer["b"]
        A = sigmoid(Z) if i == len(layers) - 1 else f(Z)
        cache.append((Z, A))
    return A[:, 0], cache


def backward_mlp(layers, cache, y, activation):
    f_grad = ACTIVATIONS[activation][1]
    dZ = (cache[-1][1] - y[:, None]) / len(y)
    grads = [None] * len(layers)
    for i in reversed(range(len(layers))):
        grads[i] = {"W": cache[i][1].T @ dZ, "b": dZ.sum(axis=0)}
        if i > 0:
            Z_prev, A_prev = cache[i]
            dZ = (dZ @ layers[i]["W"].T) * f_grad(Z_prev, A_prev)
    return grads


def train_mlp(layers, X, y, activation, learning_rate, steps):
    history = []
    for _ in range(steps):
        p, cache = forward_mlp(layers, X, activation)
        history.append(bce_loss(p, y))
        for layer, grad in zip(layers, backward_mlp(layers, cache, y, activation)):
            layer["W"] -= learning_rate * grad["W"]
            layer["b"] -= learning_rate * grad["b"]
    return history


def accuracy(layers, X, y, activation):
    return float(np.mean((forward_mlp(layers, X, activation)[0] > 0.5) == y))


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


def random_relu_net(sizes, seed):
    r = np.random.default_rng(seed)
    return [{"W": r.normal(size=(n_in, n_out)) * np.sqrt(2.0 / n_in), "b": r.normal(size=n_out) * 0.5}
            for n_in, n_out in zip(sizes[:-1], sizes[1:])]


def count_regions(layers, points):
    A = points
    bits = []
    for layer in layers[:-1]:
        Z = A @ layer["W"] + layer["b"]
        bits.append(Z > 0)
        A = relu(Z)
    return len(np.unique(np.packbits(np.concatenate(bits, axis=1), axis=1), axis=0))


def tent(x):
    return 2 * relu(x) - 4 * relu(x - 0.5)


VARIANTS = {"plain": (False, False), "norm": (False, True),
            "residual": (True, False), "residual + norm": (True, True)}


def layer_norm(h, eps=1e-5):
    std = np.sqrt(h.var(axis=1, keepdims=True) + eps)
    return (h - h.mean(axis=1, keepdims=True)) / std, std


def layer_norm_backward(du, u, std):
    return (du - du.mean(axis=1, keepdims=True) - u * (du * u).mean(axis=1, keepdims=True)) / std


def init_deep(width, depth, seed):
    r = np.random.default_rng(seed)
    return {"W_in": r.normal(size=(2, width)) / np.sqrt(2), "b_in": r.normal(size=width),
            "W": [r.normal(size=(width, width)) / np.sqrt(width) for _ in range(depth)],
            "b": [np.zeros(width) for _ in range(depth)],
            "W_out": r.normal(size=(width, 1)) / np.sqrt(width), "b_out": np.zeros(1)}


def forward_deep(params, X, residual, norm):
    h = X @ params["W_in"] + params["b_in"]
    cache = []
    for W, b in zip(params["W"], params["b"]):
        u, std = layer_norm(h) if norm else (h, None)
        a = sigmoid(u @ W + b)
        cache.append((u, std, a))
        h = h + a if residual else a
    if norm:
        h, std_top = layer_norm(h)
        cache.append(std_top)
    return sigmoid(h @ params["W_out"] + params["b_out"])[:, 0], h, cache


def backward_deep(params, X, y, residual, norm):
    p, h_top, cache = forward_deep(params, X, residual, norm)
    dz = ((p - y) / len(y))[:, None]
    grads = {"W_out": h_top.T @ dz, "b_out": dz.sum(axis=0),
             "W": [None] * len(params["W"]), "b": [None] * len(params["W"])}
    dh = dz @ params["W_out"].T
    if norm:
        dh = layer_norm_backward(dh, h_top, cache[-1])
    for l in reversed(range(len(params["W"]))):
        u, std, a = cache[l]
        dpre = dh * a * (1 - a)
        grads["W"][l] = u.T @ dpre
        grads["b"][l] = dpre.sum(axis=0)
        du = dpre @ params["W"][l].T
        dh_branch = layer_norm_backward(du, u, std) if norm else du
        dh = dh + dh_branch if residual else dh_branch
    grads["W_in"] = X.T @ dh
    grads["b_in"] = dh.sum(axis=0)
    return grads, p


def train_deep(params, X, y, residual, norm, learning_rate, steps):
    history = []
    for _ in range(steps):
        grads, p = backward_deep(params, X, y, residual, norm)
        history.append(bce_loss(p, y))
        for key in ("W_in", "b_in", "W_out", "b_out"):
            params[key] -= learning_rate * grads[key]
        for l in range(len(params["W"])):
            params["W"][l] -= learning_rate * grads["W"][l]
            params["b"][l] -= learning_rate * grads["b"][l]
    return history


# ================================================================ compute
def compute():
    X_xor = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
    y_xor = np.array([0, 1, 1, 0], dtype=float)
    W1_hand = np.array([[1.0, -1.0], [1.0, -1.0]])
    b1_hand = np.array([-0.5, 1.5])
    H_hand = (X_xor @ W1_hand + b1_hand > 0).astype(float)
    y_hand = (H_hand.sum(axis=1) - 1.5 > 0).astype(float)
    assert np.array_equal(y_hand, y_xor)

    solved = {}
    for hidden in (2, 3):
        count = 0
        for seed in range(20):
            net = init_mlp([2, hidden, 1], "sigmoid", seed=seed)
            train_mlp(net, X_xor, y_xor, "sigmoid", 2.0, 5000)
            count += bool(np.all((forward_mlp(net, X_xor, "sigmoid")[0] > 0.5) == (y_xor == 1)))
        solved[hidden] = count
    close("xor_solved_2", solved[2], "exact")
    close("xor_solved_3", solved[3], "exact")

    X_spiral, y_spiral = make_spiral()
    X_test, y_test = make_spiral(seed=7)
    line_net = init_mlp([2, 1], "sigmoid", seed=0)
    line_history = train_mlp(line_net, X_spiral, y_spiral, "sigmoid", 1.0, 3000)
    wide_net = init_mlp([2, 32, 1], "relu", seed=0)
    wide_history = train_mlp(wide_net, X_spiral, y_spiral, "relu", 0.5, 3000)
    spiral = {"line_loss": line_history[-1], "line_train_acc": accuracy(line_net, X_spiral, y_spiral, "sigmoid"),
              "line_test_acc": accuracy(line_net, X_test, y_test, "sigmoid"),
              "wide_loss": wide_history[-1], "wide_train_acc": accuracy(wide_net, X_spiral, y_spiral, "relu"),
              "wide_test_acc": accuracy(wide_net, X_test, y_test, "relu")}
    for key, value in spiral.items():
        close(key, value, "loss" if "loss" in key else "acc")

    grid_1d = np.linspace(-1.5, 1.5, 600)
    gx, gy = np.meshgrid(grid_1d, grid_1d)
    points = np.c_[gx.ravel(), gy.ravel()]
    regions = {}
    for sizes in ([2, 24, 1], [2, 12, 12, 1], [2, 8, 8, 8, 1], [2, 6, 6, 6, 6, 1], [2, 4, 4, 4, 4, 4, 4, 1]):
        name = "-".join(str(s) for s in sizes)
        regions[name] = np.mean([count_regions(random_relu_net(sizes, seed), points) for seed in range(10)])
        close("regions_" + name, regions[name], "regions")

    norms, deep = {}, {}
    for name, (residual, norm) in VARIANTS.items():
        per_seed = []
        for seed in range(5):
            grads, _ = backward_deep(init_deep(32, 20, seed), X_spiral, y_spiral, residual, norm)
            per_seed.append([np.linalg.norm(g) for g in grads["W"]])
        norms[name] = np.exp(np.log(per_seed).mean(axis=0))
        close("ratio_" + name, norms[name][0] / norms[name][-1], "log_ratio")
        params = init_deep(32, 20, seed=0)
        history = train_deep(params, X_spiral, y_spiral, residual, norm, 0.05, 1500)
        test_acc = float(np.mean((forward_deep(params, X_test, residual, norm)[0] > 0.5) == y_test))
        deep[name] = {"loss": history[-1], "test_acc": test_acc}
        close("deep_loss_" + name, history[-1], "loss")
        close("deep_test_" + name, test_acc, "acc")

    gxs, gys = np.meshgrid(np.linspace(-1.2, 1.2, 300), np.linspace(-1.2, 1.2, 300))
    p_grid = forward_mlp(wide_net, np.c_[gxs.ravel(), gys.ravel()], "relu")[0].reshape(gxs.shape)
    return dict(X_xor=X_xor, y_xor=y_xor, H_hand=H_hand, solved=solved, spiral=spiral, regions=regions,
                norms=norms, deep=deep, X_spiral=X_spiral, y_spiral=y_spiral, gxs=gxs, gys=gys, p_grid=p_grid)


# ================================================================ sheet
def sheet():
    r = compute()
    sp = r["spiral"]
    fig = new_figure("Make it deep",
                     "Hidden layers move the points until a line can separate them; depth folds space, "
                     "and residuals plus normalization keep the gradient alive")
    gs = grid(fig)

    # [0,0] formulas
    panel(fig.add_subplot(gs[0, 0]), "From a neuron to a network", [
        r"a layer: $\mathbf{h} = \sigma(\mathbf{x}W_1 + \mathbf{b}_1)$, then $p = \sigma(\mathbf{h}W_2 + b_2)$",
        r"no $\sigma$: $(\mathbf{x}W_1 + \mathbf{b}_1)W_2 + b_2 = \mathbf{x}\,\mathbf{w}' + b'$",
        r"   → any stack of linear layers is one neuron",
        "",
        r"backward, layer by layer (prerequisites 08):",
        r"$dW_\ell = H_{\ell-1}^\top dZ_\ell$,   $dH_{\ell-1} = dZ_\ell\, W_\ell^\top$",
        r"$dZ_{\ell-1} = dH_{\ell-1} \odot f\,'(Z_{\ell-1})$   ← one $f\,'$ per layer",
        "",
        r"residual: $\mathbf{h} \leftarrow \mathbf{h} + f(\mathrm{LN}(\mathbf{h}))$",
        r"   → $d\mathbf{h}$ passes down unchanged, plus the branch",
    ], fontsize=11, spacing=0.083)

    # [0,1] XOR hidden plane
    ax = fig.add_subplot(gs[0, 1])
    colors = [ORANGE if v == 1 else BLUE for v in r["y_xor"]]
    ax.scatter(r["H_hand"][:, 0], r["H_hand"][:, 1], c=colors, s=180, zorder=3, edgecolor=INK)
    s = np.linspace(-0.4, 1.4, 10)
    ax.plot(s, 1.5 - s, color=INK, linewidth=2, label="AND line  h1 + h2 = 1.5")
    labels = {(0.0, 1.0): "(0,0)", (1.0, 1.0): "(1,0) and (0,1)", (1.0, 0.0): "(1,1)"}
    for point, text in labels.items():
        ax.annotate(text, point, textcoords="offset points", xytext=(-30, 14), fontsize=10, color=INK2)
    ax.set_xlim(-0.4, 1.6)
    ax.set_ylim(-0.4, 1.5)
    ax.set_xlabel("h1 = OR(x1, x2)")
    ax.set_ylabel("h2 = NAND(x1, x2)")
    ax.set_title("XOR = AND(OR, NAND): the hidden plane")
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=9.5)

    # [0,2] spiral
    ax = fig.add_subplot(gs[0, 2])
    ax.contourf(r["gxs"], r["gys"], (r["p_grid"] > 0.5).astype(float), levels=[-0.5, 0.5, 1.5],
                colors=[BLUE_LIGHT, "#f8c9b4"], alpha=0.8)
    X, y = r["X_spiral"], r["y_spiral"]
    ax.scatter(X[y == 0, 0], X[y == 0, 1], color=BLUE, s=10, label="class 0")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], color=ORANGE, s=10, label="class 1")
    ax.set_aspect("equal")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title(f"Notebook 02's spiral: one neuron {sp['line_train_acc']:.1%},\n"
                 f"2-32-1 ReLU {sp['wide_train_acc']:.1%} (test {sp['wide_test_acc']:.0%})", fontsize=12)
    ax.legend(loc="lower right", fontsize=8.5)

    # [1,0] tent map
    ax = fig.add_subplot(gs[1, 0])
    x = np.linspace(0, 1, 2001)
    folded = x.copy()
    for k, color in zip(range(1, 4), [BLUE_LIGHT, BLUE, ORANGE]):
        folded = tent(folded)
        ax.plot(x, folded, color=color, linewidth=2 if k < 3 else 1.6, label=f"{k} layer(s), {2 * k} ReLUs: {2 ** k} pieces")
    ax.set_ylim(0, 1.35)
    ax.set_xlabel("x")
    ax.set_ylabel(r"$t^{\circ k}(x)$")
    ax.set_title(r"Depth folds: $t(x) = 2\,\mathrm{ReLU}(x) - 4\,\mathrm{ReLU}(x - \frac{1}{2})$", fontsize=12)
    ax.grid(True)
    ax.legend(loc="upper center", fontsize=8.5, ncol=1)

    # [1,1] gradient norms
    ax = fig.add_subplot(gs[1, 1])
    blocks = np.arange(1, 21)
    for name, color in [("plain", ORANGE), ("residual", MUTED), ("norm", BLUE_LIGHT), ("residual + norm", AQUA)]:
        ax.plot(blocks, r["norms"][name], "o-", color=color, markersize=3.5, linewidth=2, label=name)
    ax.set_yscale("log")
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("block (1 = nearest the input)")
    ax.set_ylabel(r"$\|\partial L / \partial W_\ell\|$ at initialization")
    ax.set_title("20 sigmoid blocks: the gradient per block")
    ax.grid(True, which="major")
    ax.legend(loc="lower right", fontsize=9)

    # [1,2] numbers
    d = r["deep"]
    rg = r["regions"]
    panel(fig.add_subplot(gs[1, 2]), "What the numbers say", [
        f"XOR solved from 20 random starts: 2-2-1 {r['solved'][2]}, 2-3-1 {r['solved'][3]}",
        f"spiral loss: one neuron {sp['line_loss']:.3f}, 2-32-1 {sp['wide_loss']:.3f}",
        "",
        f"regions of random nets, 24 units: 2-24-1 {rg['2-24-1']:.0f},",
        f"   2-8-8-8-1 {rg['2-8-8-8-1']:.0f}, six layers of 4: {rg['2-4-4-4-4-4-4-1']:.0f}",
        r"   → depth can fold, but random nets don't by default",
        "",
        f"block 1 / block 20 gradient, plain: {r['norms']['plain'][0] / r['norms']['plain'][-1]:.0e}",
        r"   (the sigmoid bound: $0.25^{20} \approx 9 \times 10^{-13}$)",
        "",
        f"trained 1,500 steps, test accuracy: plain {d['plain']['test_acc']:.0%},",
        f"   norm {d['norm']['test_acc']:.0%}, residual {d['residual']['test_acc']:.0%}, both {d['residual + norm']['test_acc']:.0%}",
    ], fontsize=10.5, spacing=0.075)

    _save(fig, folder=GPT / "img", name="03_make_it_deep.png")


if __name__ == "__main__":
    sheet()
