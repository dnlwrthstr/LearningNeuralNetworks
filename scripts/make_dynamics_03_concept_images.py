#!/usr/bin/env python3
"""Concept sheet for 04_dynamics/03_residual_networks_and_neural_odes.ipynb.

Recomputes the numbers on the sheet from the notebook's fields, data and seeds: the ResNet-to-ODE
convergence of 4.1, the adjoint gradient check of 4.2, the ResNet-gradient gaps of 4.3, the two
circle classifiers of 4.4, the flip losses of Solution 3 and the backward reconstruction of
Solution 4. The deterministic numbers are checked exactly against the values the notebook prints
(the NOTEBOOK constants below, copied because committed notebooks carry no outputs). The circle
classifiers come out of a long, chaotic training run whose last digits depend on the numpy/BLAS
build, so for them only the qualitative facts are asserted (both fit the training set, the 3-D
flow is perfect on the test points, the 2-D flow makes one to three errors in a hundred).

Writes 04_dynamics/img/03_residual_networks_and_neural_odes.png. Runs in about half a minute
(it retrains both classifiers).

Run from anywhere:  python scripts/make_dynamics_03_concept_images.py
"""
import numpy as np

from viz_style import (REPO, INK, INK2, MUTED, BLUE, ORANGE, AQUA, new_figure, grid, panel)
from viz_style import save as _save

DYNAMICS = REPO / "04_dynamics"

# Values printed by the notebook.
NOTEBOOK = {
    "resnet_errors": {4: 2.324e-01, 128: 8.194e-03},
    "gradient_gaps": {4: 5.831e-02, 128: 1.871e-03},
    "adjoint_check_W1": 2.0e-09,
    "flip_losses": (1.75e-01, 7.56e-06),
    "reconstruction_T8": 304.967817,
}


def init_field(dim, hidden, rng, scale=1.0):
    return {"W1": rng.normal(size=(dim, hidden)) * scale / np.sqrt(dim), "b1": np.zeros(hidden),
            "W2": rng.normal(size=(hidden, dim)) * scale / np.sqrt(hidden), "b2": np.zeros(dim)}


def field(p, h):
    return np.tanh(h @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]


def field_vjp(p, h, a):
    z = np.tanh(h @ p["W1"] + p["b1"])
    delta = (a @ p["W2"].T) * (1 - z ** 2)
    return delta @ p["W1"].T, {"W1": h.T @ delta, "b1": delta.sum(axis=0), "W2": z.T @ a, "b2": a.sum(axis=0)}


def rk4_forward(p, h0, T, n, keep_path=False):
    h = np.array(h0, dtype=float)
    dt = T / n
    path = [h.copy()]
    for _ in range(n):
        k1 = field(p, h)
        k2 = field(p, h + dt / 2 * k1)
        k3 = field(p, h + dt / 2 * k2)
        k4 = field(p, h + dt * k3)
        h = h + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        path.append(h.copy())
    return np.array(path) if keep_path else h


def adjoint_backward(p, hT, aT, T, n):
    dt = -T / n
    keys = list(p)

    def rhs(h, a):
        a_h, a_t = field_vjp(p, h, a)
        return field(p, h), -a_h, {k: -a_t[k] for k in keys}

    h, a = hT.copy(), aT.copy()
    g = {k: np.zeros_like(v) for k, v in p.items()}
    for _ in range(n):
        f1, a1, g1 = rhs(h, a)
        f2, a2, g2 = rhs(h + dt / 2 * f1, a + dt / 2 * a1)
        f3, a3, g3 = rhs(h + dt / 2 * f2, a + dt / 2 * a2)
        f4, a4, g4 = rhs(h + dt * f3, a + dt * a3)
        h = h + dt / 6 * (f1 + 2 * f2 + 2 * f3 + f4)
        a = a + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        for k in keys:
            g[k] = g[k] + dt / 6 * (g1[k] + 2 * g2[k] + 2 * g3[k] + g4[k])
    return a, g, h


def resnet_forward(p, h0, T, L):
    h = np.array(h0, dtype=float)
    states = [h.copy()]
    for _ in range(L):
        h = h + T / L * field(p, h)
        states.append(h.copy())
    return states


def resnet_backward(p, states, aT, T):
    L = len(states) - 1
    a = aT.copy()
    g = {k: np.zeros_like(v) for k, v in p.items()}
    for layer in reversed(range(L)):
        a_h, a_t = field_vjp(p, states[layer], a)
        for k in g:
            g[k] = g[k] + T / L * a_t[k]
        a = a + T / L * a_h
    return a, g


class Adam:
    def __init__(self, params, lr=0.02):
        self.lr = lr
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = 0.9 * self.m[k] + 0.1 * grads[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * grads[k] ** 2
            params[k] = params[k] - self.lr * (self.m[k] / (1 - 0.9 ** self.t)) / (
                np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8)


def make_circles(n, rng):
    radius = np.r_[rng.uniform(0, 1, n // 2), rng.uniform(2, 3, n // 2)]
    angle = rng.uniform(0, 2 * np.pi, n)
    return np.column_stack([radius * np.cos(angle), radius * np.sin(angle)]), np.r_[np.zeros(n // 2), np.ones(n // 2)]


# ================================================================ compute
def compute():
    r = {}
    # 4.1
    rng = np.random.default_rng(0)
    demo_field = init_field(2, 16, rng, scale=1.5)
    demo_points = rng.normal(size=(5, 2))
    reference = rk4_forward(demo_field, demo_points, 1.0, 2000)
    r["depths"] = np.array([4, 8, 16, 32, 64, 128])
    r["resnet_errors"] = {L: np.max(np.abs(resnet_forward(demo_field, demo_points, 1.0, L)[-1] - reference))
                          for L in r["depths"]}
    r["demo"] = (demo_field, demo_points)

    # 4.2 and 4.3
    rng = np.random.default_rng(1)
    check_field = init_field(3, 8, rng)
    rng.normal(size=(4, 3))
    rng.normal(size=(4, 3))
    h0 = rng.normal(size=(5, 3))
    hT = rk4_forward(check_field, h0, 1.0, 200)
    _, adjoint_grads, _ = adjoint_backward(check_field, hT, hT.copy(), 1.0, 200)
    numeric = np.zeros_like(check_field["W1"])
    for index in np.ndindex(numeric.shape):
        plus = {k: v.copy() for k, v in check_field.items()}
        minus = {k: v.copy() for k, v in check_field.items()}
        plus["W1"][index] += 1e-6
        minus["W1"][index] -= 1e-6
        numeric[index] = (0.5 * np.sum(rk4_forward(plus, h0, 1.0, 200) ** 2)
                          - 0.5 * np.sum(rk4_forward(minus, h0, 1.0, 200) ** 2)) / 2e-6
    r["adjoint_check_W1"] = np.max(np.abs(numeric - adjoint_grads["W1"])) / np.max(np.abs(numeric))
    flat = lambda g: np.concatenate([g[k].ravel() for k in check_field])
    continuous = flat(adjoint_grads)
    r["gradient_gaps"] = {}
    for L in r["depths"]:
        states = resnet_forward(check_field, h0, 1.0, L)
        _, grads = resnet_backward(check_field, states, states[-1].copy(), 1.0)
        r["gradient_gaps"][L] = np.linalg.norm(flat(grads) - continuous) / np.linalg.norm(continuous)

    # 4.4
    X_train, y_train = make_circles(300, np.random.default_rng(0))
    X_test, y_test = make_circles(5000, np.random.default_rng(9))
    r["circles"] = {}
    for extra in (0, 1):
        rng = np.random.default_rng(1)
        dim = 2 + extra
        params = init_field(dim, 32, rng)
        readout = {"w": rng.normal(size=dim) * 0.1, "b": np.zeros(1)}
        opt_f, opt_r = Adam(params), Adam(readout)
        H0 = np.column_stack([X_train, np.zeros((300, extra))])
        for _ in range(1500):
            hT = rk4_forward(params, H0, 1.0, 10)
            prob = 1 / (1 + np.exp(-(hT @ readout["w"] + readout["b"][0])))
            d = (prob - y_train) / 300
            _, g, _ = adjoint_backward(params, hT, np.outer(d, readout["w"]), 1.0, 10)
            opt_f.step(params, g)
            opt_r.step(readout, {"w": hT.T @ d, "b": np.array([d.sum()])})

        def predict(X):
            hT = rk4_forward(params, np.column_stack([X, np.zeros((len(X), extra))]), 1.0, 10)
            return (hT @ readout["w"] + readout["b"][0]) > 0

        grid_1d = np.linspace(-3.4, 3.4, 160)
        G1, G2 = np.meshgrid(grid_1d, grid_1d)
        region = predict(np.column_stack([G1.ravel(), G2.ravel()])).reshape(G1.shape)
        r["circles"][extra] = {"train": np.mean(predict(X_train) == y_train),
                               "test": np.mean(predict(X_test) == y_test),
                               "region": (G1, G2, region), "errors": X_test[predict(X_test) != y_test]}
    r["circle_data"] = (X_train, y_train)

    # Solution 3
    xs = np.linspace(-1, 1, 41)[:, None]
    target = -xs[:, 0]
    r["flip_losses"] = []
    for extra in (0, 1):
        rng = np.random.default_rng(0)
        params = init_field(1 + extra, 16, rng)
        opt = Adam(params)
        H0 = np.column_stack([xs, np.zeros((41, extra))])
        for _ in range(1500):
            hT = rk4_forward(params, H0, 1.0, 10)
            aT = np.zeros_like(hT)
            aT[:, 0] = (hT[:, 0] - target) / 41
            _, g, _ = adjoint_backward(params, hT, aT, 1.0, 10)
            opt.step(params, g)
        r["flip_losses"].append(0.5 * np.mean((rk4_forward(params, H0, 1.0, 10)[:, 0] - target) ** 2))

    # Solution 4, T = 8
    h, dt = 2.0, 1 / 50
    for _ in range(400):
        k1 = -5 * (h - 1)
        k2 = -5 * (h + dt / 2 * k1 - 1)
        k3 = -5 * (h + dt / 2 * k2 - 1)
        k4 = -5 * (h + dt * k3 - 1)
        h = h + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    for _ in range(400):
        k1 = -5 * (h - 1)
        k2 = -5 * (h - dt / 2 * k1 - 1)
        k3 = -5 * (h - dt / 2 * k2 - 1)
        k4 = -5 * (h - dt * k3 - 1)
        h = h - dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    r["reconstruction_T8"] = h
    return r


def check(r):
    for L, value in NOTEBOOK["resnet_errors"].items():
        assert abs(r["resnet_errors"][L] / value - 1) < 3e-3, L
    for L, value in NOTEBOOK["gradient_gaps"].items():
        assert abs(r["gradient_gaps"][L] / value - 1) < 3e-3, L
    assert r["adjoint_check_W1"] < 1e-8
    assert abs(r["flip_losses"][0] - NOTEBOOK["flip_losses"][0]) < 6e-4
    assert r["flip_losses"][1] < 1e-4
    assert abs(r["reconstruction_T8"] - NOTEBOOK["reconstruction_T8"]) < 1e-3
    assert r["circles"][0]["train"] == 1.0 and r["circles"][1]["train"] == 1.0
    assert r["circles"][1]["test"] == 1.0
    assert 0.97 <= r["circles"][0]["test"] <= 0.995, r["circles"][0]["test"]


# ================================================================ sheet
def sheet():
    r = compute()
    check(r)
    fig = new_figure("Residual networks and neural ODEs",
                     r"$h_{l+1} = h_l + \Delta t\, f(h_l)$ is an Euler step: depth is time, "
                     r"backpropagation is a discretized adjoint, and flows cannot tear")
    gs = grid(fig)

    # [0,0] formulas
    panel(fig.add_subplot(gs[0, 0]), "The equations", [
        r"ResNet: $h_{l+1} = h_l + \Delta t\, f(h_l)$,  $\Delta t = T/L$",
        r"neural ODE: $h' = f(h;\theta)$,  output $h(T)$  (RK4)",
        r"adjoint $a = \partial\mathcal{L}/\partial h(t)$:  $a' = -a\,\partial f/\partial h$",
        r"$d\mathcal{L}/d\theta = \int_0^T a\;\partial f/\partial\theta\; dt$",
        r"   solved backward with $h$: constant memory",
        r"backprop through a ResNet:",
        r"   $a_l = a_{l+1}(I + \Delta t\,\partial f/\partial h)$ = Euler on the adjoint",
        r"unique solutions $\Rightarrow$ trajectories never cross:",
        r"   no flip in 1-D, no unwrapping of rings in 2-D",
    ], fontsize=10.9, spacing=0.092)

    # [0,1] ResNet vs ODE
    ax = fig.add_subplot(gs[0, 1])
    demo_field, demo_points = r["demo"]
    gx, gy = np.meshgrid(np.linspace(-3, 3, 17), np.linspace(-3, 3, 17))
    arrows = field(demo_field, np.column_stack([gx.ravel(), gy.ravel()]))
    ax.quiver(gx, gy, arrows[:, 0].reshape(gx.shape), arrows[:, 1].reshape(gx.shape), color=MUTED, width=0.003, alpha=0.6)
    exact = rk4_forward(demo_field, demo_points, 1.0, 200, keep_path=True)
    coarse = np.array(resnet_forward(demo_field, demo_points, 1.0, 4))
    for k in range(len(demo_points)):
        ax.plot(exact[:, k, 0], exact[:, k, 1], color=INK, lw=2, label="ODE" if k == 0 else None)
        ax.plot(coarse[:, k, 0], coarse[:, k, 1], "o-", color=ORANGE, lw=1.2, markersize=4,
                label="ResNet, 4 layers" if k == 0 else None)
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_aspect("equal")
    ax.set_title("Residual layers are Euler steps")
    ax.legend(loc="lower right", fontsize=9)

    # [0,2] convergence
    ax = fig.add_subplot(gs[0, 2])
    depths = r["depths"]
    ax.loglog(depths, [r["resnet_errors"][L] for L in depths], "o-", color=BLUE, lw=2, label="output vs ODE")
    ax.loglog(depths, [r["gradient_gaps"][L] for L in depths], "s-", color=ORANGE, lw=2, label="gradient vs adjoint")
    ax.set_xlabel("depth L")
    ax.set_ylabel("relative difference")
    ax.set_title("Deeper ResNet $\\to$ neural ODE (slope −1)")
    ax.grid(True, which="both")
    ax.legend(loc="upper right", fontsize=9.5)

    # [1,0] and [1,1] decision regions
    X_train, y_train = r["circle_data"]
    for col, extra in ((0, 0), (1, 1)):
        ax = fig.add_subplot(gs[1, col])
        G1, G2, region = r["circles"][extra]["region"]
        ax.contourf(G1, G2, region, levels=[-0.5, 0.5, 1.5], colors=["#cfe2f7", "#f9dcc7"])
        ax.scatter(X_train[y_train == 0, 0], X_train[y_train == 0, 1], s=6, color=BLUE)
        ax.scatter(X_train[y_train == 1, 0], X_train[y_train == 1, 1], s=6, color=ORANGE)
        errors = r["circles"][extra]["errors"]
        ax.scatter(errors[:, 0], errors[:, 1], marker="x", s=18, color=INK)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{2 + extra}-D flow: test accuracy {r['circles'][extra]['test']:.3f}")

    # [1,2] numbers
    e = r["resnet_errors"]
    gg = r["gradient_gaps"]
    panel(fig.add_subplot(gs[1, 2]), "What the numbers say", [
        f"ResNet vs ODE output: L = 4: {e[4]:.1e}, L = 128: {e[128]:.1e}",
        f"ResNet vs adjoint gradient: L = 4: {gg[4]:.1e}, L = 128: {gg[128]:.1e}",
        f"adjoint vs finite differences: {r['adjoint_check_W1']:.0e} relative",
        "circles, both flows fit the training set;",
        f"   fresh points: 2-D {r['circles'][0]['test']:.3f}, augmented 3-D {r['circles'][1]['test']:.3f}",
        f"fit x → −x: 1-D flow stuck at {r['flip_losses'][0]:.3f} (best monotone),",
        f"   2-D flow {r['flip_losses'][1]:.1e}",
        "rebuilding h(0) = 2 backward through h' = −5(h − 1), T = 8:",
        f"   {r['reconstruction_T8']:.1f}",
    ], fontsize=10.4, spacing=0.087)

    _save(fig, folder=DYNAMICS / "img", name="03_residual_networks_and_neural_odes.png")


if __name__ == "__main__":
    sheet()
