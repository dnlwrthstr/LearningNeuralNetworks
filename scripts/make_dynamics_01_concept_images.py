#!/usr/bin/env python3
"""Concept sheet for 04_dynamics/01_gradient_flow.ipynb.

Recomputes every number on the sheet from the notebook's losses, network and seeds (the step
counts of 4.1 and 4.2, the flat-minimum runs of 4.3, the modified-loss gaps of 4.4, the
edge-of-stability runs of 4.5 and Solution 6, and the feature-scaling speed-up of Solution 3) and
checks them against the values the notebook prints. Everything is CPU numpy with fixed seeds, so
the checks are exact up to the printed rounding. The values are the NOTEBOOK constants below,
copied into this script because committed notebooks carry no outputs: update them when the
notebook's printed numbers change.

Writes 04_dynamics/img/01_gradient_flow.png. Runs in about ten seconds.

Run from anywhere:  python scripts/make_dynamics_01_concept_images.py
"""
import numpy as np

from viz_style import (REPO, INK, INK2, MUTED, BLUE, ORANGE, AQUA, new_figure, grid, panel)
from viz_style import save as _save

DYNAMICS = REPO / "04_dynamics"

# Values printed by the notebook.
NOTEBOOK = {
    "best_steps": 87,
    "kappa_steps": {10: 64, 100: 649, 1000: 6290},
    "flow_sharpness": 9.180501,
    "gd_sharpness": {0.25: 6.4320, 0.3: 2.9727},
    "modified_gaps_0025": (1.300e-02, 3.002e-04),
    "eos_final": 3.996, "eos_loss_rises": 1294,
    "late_sharpness": {0.35: 5.711, 0.7: 2.860, 0.8: 2.504},
    "speedup": 147,
}


def gradient_descent_end(gradient, theta0, eta, n_steps):
    theta = np.array(theta0, dtype=float)
    for _ in range(n_steps):
        theta = theta - eta * gradient(theta)
    return theta


def steps_to_shrink(gradient, theta0, eta, factor=1e3, max_steps=1_000_000):
    theta = np.array(theta0, dtype=float)
    target = np.linalg.norm(theta) / factor
    for step in range(1, max_steps + 1):
        theta = theta - eta * gradient(theta)
        norm = np.linalg.norm(theta)
        if norm < target:
            return step
        if not np.isfinite(norm) or norm > 1e12:
            return None
    return None


def rk4_end(gradient, theta0, t_end, n_steps):
    h = t_end / n_steps
    theta = np.array(theta0, dtype=float)
    for _ in range(n_steps):
        k1 = -gradient(theta)
        k2 = -gradient(theta + h / 2 * k1)
        k3 = -gradient(theta + h / 2 * k2)
        k4 = -gradient(theta + h * k3)
        theta = theta + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return theta


def factorization_gradient(p):
    residual = p[0] * p[1] - 1
    return np.array([residual * p[1], residual * p[0]])


def wavy_gradient(p):
    residual = p[1] - np.sin(p[0])
    return np.array([p[0] - 2 * residual * np.cos(p[0]), 2 * residual])


# the network of section 4.5
X_FIT = np.linspace(-2, 2, 40)[:, None]
Y_FIT = np.sin(2 * X_FIT[:, 0])
HIDDEN = 12


def loss_and_gradient(p):
    W1 = p[:HIDDEN].reshape(1, HIDDEN)
    b1 = p[HIDDEN:2 * HIDDEN]
    W2 = p[2 * HIDDEN:3 * HIDDEN].reshape(HIDDEN, 1)
    b2 = p[3 * HIDDEN]
    A = np.tanh(X_FIT @ W1 + b1)
    residual = (A @ W2)[:, 0] + b2 - Y_FIT
    d_out = residual / len(Y_FIT)
    d_Z = (d_out[:, None] @ W2.T) * (1 - A ** 2)
    gradient = np.concatenate([(X_FIT.T @ d_Z).ravel(), d_Z.sum(axis=0), (A.T @ d_out[:, None]).ravel(), [d_out.sum()]])
    return 0.5 * np.mean(residual ** 2), gradient


def sharpness(p, eps=1e-5):
    n = len(p)
    hessian = np.zeros((n, n))
    for j in range(n):
        step = np.zeros(n)
        step[j] = eps
        hessian[:, j] = (loss_and_gradient(p + step)[1] - loss_and_gradient(p - step)[1]) / (2 * eps)
    return np.linalg.eigvalsh((hessian + hessian.T) / 2).max()


def initial_parameters():
    rng = np.random.default_rng(0)
    scales = np.r_[np.ones(HIDDEN), 0.5 * np.ones(HIDDEN), np.ones(HIDDEN) / np.sqrt(HIDDEN), [0.0]]
    return rng.normal(size=3 * HIDDEN + 1) * scales


def train(eta, steps=6000, record_every=100):
    p = initial_parameters()
    losses, sharp_steps, sharp_values = [], [], []
    for step in range(steps + 1):
        loss, gradient = loss_and_gradient(p)
        losses.append(loss)
        if step % record_every == 0:
            sharp_steps.append(step)
            sharp_values.append(sharpness(p))
        p = p - eta * gradient
    return np.array(losses), np.array(sharp_steps), np.array(sharp_values)


# ================================================================ compute
def compute():
    r = {}
    H1 = np.diag([2.0, 50.0])
    r["eta_scan"] = np.linspace(0.003, 0.0399, 60)
    r["steps_scan"] = [steps_to_shrink(lambda th: H1 @ th, [1.0, 1.0], eta) for eta in r["eta_scan"]]
    r["best_steps"] = steps_to_shrink(lambda th: H1 @ th, [1.0, 1.0], 2 / 52)

    rng = np.random.default_rng(0)
    r["kappa_steps"] = {}
    for kappa in (10, 100, 1000):
        Q, _ = np.linalg.qr(rng.normal(size=(10, 10)))
        H = Q @ np.diag(np.geomspace(1.0, kappa, 10)) @ Q.T
        start = rng.normal(size=10)
        r["kappa_steps"][kappa] = steps_to_shrink(lambda th: H @ th, start, 2 / (1 + kappa), factor=1e6)

    a_end, b_end = rk4_end(factorization_gradient, [3.0, 0.2], 50.0, 50_000)
    r["flow_sharpness"] = a_end ** 2 + b_end ** 2
    r["eta_ab"] = np.linspace(0.02, 0.34, 33)
    r["sharp_ab"] = []
    for eta in r["eta_ab"]:
        end = gradient_descent_end(factorization_gradient, [3.0, 0.2], eta, 20_000)
        r["sharp_ab"].append(np.sum(end ** 2) if np.all(np.isfinite(end)) else np.nan)
    r["gd_sharpness"] = {eta: np.sum(gradient_descent_end(factorization_gradient, [3.0, 0.2], eta, 20_000) ** 2)
                         for eta in (0.25, 0.3)}

    start_xy = np.array([2.0, -1.0])
    flow_L = rk4_end(wavy_gradient, start_xy, 2.0, 4000)
    r["modified"] = []
    for eta in (0.2, 0.1, 0.05, 0.025):
        def modified(p, eta=eta):
            g = wavy_gradient(p)
            return g + eta / 2 * (wavy_gradient(p + 1e-6 * g) - wavy_gradient(p - 1e-6 * g)) / 2e-6
        descent = gradient_descent_end(wavy_gradient, start_xy, eta, int(round(2.0 / eta)))
        flow_mod = rk4_end(modified, start_xy, 2.0, 4000)
        r["modified"].append((eta, np.linalg.norm(descent - flow_L), np.linalg.norm(descent - flow_mod)))
    r["modified_gaps_0025"] = r["modified"][-1][1:]

    r["eos"] = {eta: train(eta) for eta in (0.05, 0.2, 0.5)}
    losses, _, sharp_values = r["eos"][0.5]
    r["eos_final"] = sharp_values[-1]
    r["eos_loss_rises"] = int(np.sum(np.diff(losses) > 0))
    r["late_sharpness"] = {eta: train(eta, record_every=250)[2][-1] for eta in (0.35, 0.7, 0.8)}

    rng = np.random.default_rng(1)
    features = rng.normal(size=(500, 2)) * np.array([1.0, 10.0])
    targets = features @ np.array([2.0, -0.3])

    def fit_steps(X):
        hessian = X.T @ X / len(X)
        eigenvalues = np.linalg.eigvalsh(hessian)
        eta = 2 / (eigenvalues.min() + eigenvalues.max())
        w_star = np.linalg.solve(hessian, X.T @ targets / len(X))
        w = np.zeros(2)
        for step in range(1, 1_000_000):
            w = w - eta * X.T @ (X @ w - targets) / len(X)
            if np.linalg.norm(w - w_star) < 1e-6 * np.linalg.norm(w_star):
                return step

    standardized = (features - features.mean(axis=0)) / features.std(axis=0)
    r["speedup"] = round(fit_steps(features) / fit_steps(standardized))
    return r


def check(r):
    assert r["best_steps"] == NOTEBOOK["best_steps"]
    assert r["kappa_steps"] == NOTEBOOK["kappa_steps"], r["kappa_steps"]
    assert abs(r["flow_sharpness"] - NOTEBOOK["flow_sharpness"]) < 6e-7
    for eta, value in NOTEBOOK["gd_sharpness"].items():
        assert abs(r["gd_sharpness"][eta] - value) < 6e-5, eta
    for got, want in zip(r["modified_gaps_0025"], NOTEBOOK["modified_gaps_0025"]):
        assert abs(got / want - 1) < 3e-3
    assert abs(r["eos_final"] - NOTEBOOK["eos_final"]) < 6e-4
    assert r["eos_loss_rises"] == NOTEBOOK["eos_loss_rises"]
    for eta, value in NOTEBOOK["late_sharpness"].items():
        assert abs(r["late_sharpness"][eta] - value) < 6e-4, eta
    assert r["speedup"] == NOTEBOOK["speedup"]


# ================================================================ sheet
def sheet():
    r = compute()
    check(r)
    fig = new_figure("Gradient flow",
                     r"Gradient descent is Euler's method on $\theta' = -\nabla L$: the learning rate is a time step, "
                     r"its limit is $2/\lambda_{\max}$, and the dynamics bend the curvature to fit")
    gs = grid(fig)

    # [0,0] formulas
    panel(fig.add_subplot(gs[0, 0]), "The picture", [
        r"flow $\theta' = -\nabla L$;  GD = Euler with $h = \eta$,  $t = n\eta$",
        r"$\frac{d}{dt}L = -\|\nabla L\|^2$:  the loss is a Lyapunov function",
        r"quadratic: $e_i \leftarrow (1 - \eta\lambda_i)\,e_i$",
        r"   stable iff $\eta < 2/\lambda_{\max}$;  steps $\propto \kappa = \lambda_{\max}/\lambda_{\min}$",
        r"sharpness $S = \lambda_{\max}(\nabla^2 L)$:",
        r"   GD cannot settle where $S > 2/\eta$",
        r"GD $\approx$ flow on $L + \frac{\eta}{4}\|\nabla L\|^2$  (error $O(\eta^2)$)",
        r"networks: $S$ rises, then rides at $2/\eta$",
        r"   (the edge of stability)",
    ], fontsize=11.0, spacing=0.092)

    # [0,1] steps vs eta
    ax = fig.add_subplot(gs[0, 1])
    ax.semilogy(r["eta_scan"], r["steps_scan"], color=BLUE, lw=2.2)
    ax.axvline(0.04, color=ORANGE, ls="--", lw=1.5)
    ax.axvline(2 / 52, color=INK, ls=":", lw=1.2)
    ax.text(0.0402, 400, "limit 2/50", color=ORANGE, fontsize=10, rotation=90, va="bottom")
    ax.text(2 / 52 - 0.001, 130, f"best η = 2/52:\n{r['best_steps']} steps", fontsize=10, ha="right")
    ax.set_xlabel(r"learning rate $\eta$")
    ax.set_ylabel("steps to shrink 1000x")
    ax.set_title(r"$\frac{1}{2}(2\theta_1^2 + 50\theta_2^2)$: steps against $\eta$")
    ax.grid(True, which="both")

    # [0,2] flat minima
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(r["eta_ab"], r["sharp_ab"], "o-", color=BLUE, markersize=4, lw=1.6, label="GD: sharpness where it ends")
    eta_line = np.linspace(0.02, 0.34, 200)
    ax.plot(eta_line, 2 / eta_line, "--", color=ORANGE, lw=1.6, label=r"$2/\eta$")
    ax.axhline(r["flow_sharpness"], color=INK, ls=":", lw=1.4, label=f"flow ends at {r['flow_sharpness']:.2f}")
    ax.set_ylim(0, 16)
    ax.set_xlabel(r"learning rate $\eta$")
    ax.set_ylabel(r"sharpness $a^2 + b^2$")
    ax.set_title(r"$\frac{1}{2}(ab - 1)^2$ from $(3, 0.2)$")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=9.5)

    # [1,0] modified loss
    ax = fig.add_subplot(gs[1, 0])
    etas = np.array([row[0] for row in r["modified"]])
    ax.loglog(etas, [row[1] for row in r["modified"]], "o-", color=ORANGE, lw=2, label="GD vs flow of L  (slope 1)")
    ax.loglog(etas, [row[2] for row in r["modified"]], "s-", color=BLUE, lw=2,
              label=r"GD vs flow of $L + \frac{\eta}{4}\|\nabla L\|^2$  (slope 2)")
    ax.set_xlabel(r"learning rate $\eta$")
    ax.set_ylabel("distance at flow time 2")
    ax.set_xticks([0.025, 0.05, 0.1, 0.2])
    ax.set_xticklabels(["0.025", "0.05", "0.1", "0.2"])
    ax.minorticks_off()
    ax.set_title("Gradient descent follows a modified loss")
    ax.grid(True, which="both")
    ax.legend(loc="lower right", fontsize=9)

    # [1,1] edge of stability
    ax = fig.add_subplot(gs[1, 1])
    for eta, color in ((0.05, BLUE), (0.2, AQUA), (0.5, ORANGE)):
        _, steps, values = r["eos"][eta]
        ax.plot(steps, values, color=color, lw=2, label=f"η = {eta}")
    ax.axhline(4.0, color=ORANGE, ls="--", lw=1.3)
    ax.text(3900, 4.2, "2/η = 4", color=ORANGE, fontsize=10)
    ax.set_ylim(0, 9)
    ax.set_xlabel("step")
    ax.set_ylabel("sharpness")
    ax.set_title("37-parameter network: the edge of stability")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=9.5)

    # [1,2] numbers
    k = r["kappa_steps"]
    late = r["late_sharpness"]
    gaps = r["modified_gaps_0025"]
    panel(fig.add_subplot(gs[1, 2]), "What the numbers say", [
        f"κ = 10, 100, 1000 at the best η: {k[10]}, {k[100]}, {k[1000]:,} steps",
        f"(ab − 1)²/2: flow ends at sharpness {r['flow_sharpness']:.3f};",
        f"   GD: η = 0.25 → {r['gd_sharpness'][0.25]:.3f} (< 8),  η = 0.3 → {r['gd_sharpness'][0.3]:.3f} (< 6.67)",
        f"η = 0.025: GD − flow of L {gaps[0]:.1e}, of modified loss {gaps[1]:.1e}",
        f"network, η = 0.5: sharpness ends at {r['eos_final']:.3f},",
        f"   loss rose in {r['eos_loss_rises']:,} of 6,000 steps",
        f"late sharpness vs 2/η: {late[0.35]:.3f} / 5.714,  {late[0.7]:.3f} / 2.857,",
        f"   {late[0.8]:.3f} / 2.500",
        f"standardizing two features (scales 1, 10): {r['speedup']}x fewer steps",
    ], fontsize=10.3, spacing=0.087)

    _save(fig, folder=DYNAMICS / "img", name="01_gradient_flow.png")


if __name__ == "__main__":
    sheet()
