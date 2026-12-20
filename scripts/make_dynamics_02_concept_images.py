#!/usr/bin/env python3
"""Concept sheet for 04_dynamics/02_momentum_as_a_heavy_ball.ipynb.

Recomputes every number on the sheet from the notebook's losses and seeds (the step counts of
4.1 and 4.4, the beta scan of 4.5, the Rosenbrock and rippled-loss runs of 4.6 and 4.7, the
energy count of Solution 4 and the three-cycle of Solution 6) and checks them against the values
the notebook prints. Everything is CPU numpy with fixed seeds, so the checks are exact up to the
printed rounding. The values are the NOTEBOOK constants below, copied into this script because
committed notebooks carry no outputs: update them when the notebook's printed numbers change.

Writes 04_dynamics/img/02_momentum_as_a_heavy_ball.png. Runs in a few seconds.

Run from anywhere:  python scripts/make_dynamics_02_concept_images.py
"""
import numpy as np

from viz_style import (REPO, INK, INK2, MUTED, BLUE, ORANGE, AQUA, new_figure, grid, panel)
from viz_style import save as _save

DYNAMICS = REPO / "04_dynamics"

# Values printed by the notebook.
NOTEBOOK = {
    "quad_steps": {"gd": 691, "hb": 93, "nag": 155},
    "kappa_steps": {"gd": [64, 649, 6290, 66583], "hb": [25, 89, 295, 1043], "nag": [39, 144, 464, 1521]},
    "best_beta": 0.7,
    "rosen": {"gd": 5390, "hb95": 323, "nag95": 171},
    "wash_end": {0.9: 5.5386, 0.95: -0.5049},
    "ode_rises": (4377, 0),
    "cycle": (-1.8024, 2.1159, 0.6465),
}


def step(method, gradient, theta, previous, eta, beta=0.0):
    if method == "gd":
        return theta - eta * gradient(theta), theta
    if method == "hb":
        return theta - eta * gradient(theta) + beta * (theta - previous), theta
    look = theta + beta * (theta - previous)
    return look - eta * gradient(look), theta


def run(method, gradient, theta0, eta, beta, n_steps):
    theta = np.array(theta0, dtype=float)
    previous = theta.copy()
    path = [theta.copy()]
    for _ in range(n_steps):
        theta, previous = step(method, gradient, theta, previous, eta, beta)
        path.append(theta.copy())
    return np.array(path)


def steps_to_shrink(method, gradient, theta0, eta, beta=0.0, factor=1e6, max_steps=1_000_000):
    theta = np.array(theta0, dtype=float)
    previous = theta.copy()
    target = np.linalg.norm(theta) / factor
    for n in range(1, max_steps + 1):
        theta, previous = step(method, gradient, theta, previous, eta, beta)
        norm = np.linalg.norm(theta)
        if norm < target:
            return n
        if not np.isfinite(norm) or norm > 1e12:
            return None
    return None


def polyak(mu, L):
    kappa = L / mu
    return 4 / (np.sqrt(L) + np.sqrt(mu)) ** 2, ((np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)) ** 2


def nesterov_tuning(mu, L):
    kappa = L / mu
    return 1 / L, (np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1)


def factor_gd(lam, eta):
    return abs(1 - eta * lam)


def factor_hb(lam, eta, beta):
    return np.max(np.abs(np.roots([1.0, -(1 + beta - eta * lam), beta])))


def factor_nag(lam, eta, beta):
    return np.max(np.abs(np.roots([1.0, -(1 + beta) * (1 - eta * lam), beta * (1 - eta * lam)])))


def washboard(theta):
    return 0.05 * theta ** 2 + 0.3 * np.sin(3 * theta)


# ================================================================ compute
def compute():
    r = {}
    H = np.diag([1.0, 100.0])
    grad = lambda th: H @ th
    start = np.array([1.0, 1.0])
    eta_hb, beta_hb = polyak(1.0, 100.0)
    eta_nag, beta_nag = nesterov_tuning(1.0, 100.0)
    r["params"] = (eta_hb, beta_hb, eta_nag, beta_nag)
    r["quad_steps"] = {"gd": steps_to_shrink("gd", grad, start, 2 / 101),
                       "hb": steps_to_shrink("hb", grad, start, eta_hb, beta_hb),
                       "nag": steps_to_shrink("nag", grad, start, eta_nag, beta_nag)}

    rng = np.random.default_rng(0)
    r["kappas"] = [10, 100, 1000, 10000]
    r["kappa_steps"] = {"gd": [], "hb": [], "nag": []}
    for kappa in r["kappas"]:
        Q, _ = np.linalg.qr(rng.normal(size=(10, 10)))
        H_k = Q @ np.diag(np.geomspace(1.0, kappa, 10)) @ Q.T
        start_k = rng.normal(size=10)
        g_k = lambda th, H_k=H_k: H_k @ th
        eta_p, beta_p = polyak(1.0, kappa)
        eta_n, beta_n = nesterov_tuning(1.0, kappa)
        r["kappa_steps"]["gd"].append(steps_to_shrink("gd", g_k, start_k, 2 / (1 + kappa)))
        r["kappa_steps"]["hb"].append(steps_to_shrink("hb", g_k, start_k, eta_p, beta_p))
        r["kappa_steps"]["nag"].append(steps_to_shrink("nag", g_k, start_k, eta_n, beta_n))

    r["beta_values"] = np.round(np.arange(0.0, 0.96, 0.05), 2)
    r["beta_steps"] = [steps_to_shrink("hb", grad, start, eta_hb, b) for b in r["beta_values"]]
    finite = [(b, s) for b, s in zip(r["beta_values"], r["beta_steps"]) if s is not None]
    r["best_beta"] = min(finite, key=lambda item: item[1])[0]

    def rosen(p):
        return (1 - p[0]) ** 2 + 20 * (p[1] - p[0] ** 2) ** 2

    def rosen_grad(p):
        return np.array([-2 * (1 - p[0]) - 80 * p[0] * (p[1] - p[0] ** 2), 40 * (p[1] - p[0] ** 2)])

    def first_below(path):
        values = np.array([rosen(p) for p in path])
        return int(np.nonzero(values < 1e-8)[0][0])

    rs = np.array([-1.5, 2.0])
    r["rosen"] = {"gd": first_below(run("gd", rosen_grad, rs, 0.004, 0.0, 8000)),
                  "hb95": first_below(run("hb", rosen_grad, rs, 0.004, 0.95, 8000)),
                  "nag95": first_below(run("nag", rosen_grad, rs, 0.004, 0.95, 8000))}

    wash_grad = lambda th: 0.1 * th + 0.9 * np.cos(3 * th)
    r["wash_paths"] = {b: run("hb", wash_grad, np.array([6.0]), 0.05, b, 5000)[:, 0] for b in (0.0, 0.9, 0.95)}
    r["wash_end"] = {b: r["wash_paths"][b][-1] for b in (0.9, 0.95)}

    # Solution 4: continuous heavy ball with RK4
    h = 10.0 / 10_000
    state = np.array([1.0, 1.0, 0.0, 0.0])
    f = lambda s: np.concatenate([s[2:], -2.0 * s[2:] - H @ s[:2]])
    losses, energies = [], []
    for _ in range(10_001):
        losses.append(0.5 * s_quad(state[:2], H))
        energies.append(losses[-1] + 0.5 * state[2:] @ state[2:])
        k1 = f(state)
        k2 = f(state + h / 2 * k1)
        k3 = f(state + h / 2 * k2)
        k4 = f(state + h * k3)
        state = state + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    losses, energies = np.array(losses[:10_001]), np.array(energies[:10_001])
    r["ode_rises"] = (int(np.sum(np.diff(losses) > 0)), int(np.sum(np.diff(energies) > 1e-15)))

    def piecewise_gradient(x):
        x = x[0]
        return np.array([25 * x if x < 1 else (x + 24 if x < 2 else 25 * x - 24)])

    eta_6, beta_6 = polyak(1.0, 25.0)
    r["cycle"] = tuple(run("hb", piecewise_gradient, np.array([3.3]), eta_6, beta_6, 300)[-3:, 0])
    return r


def s_quad(theta, H):
    return theta @ H @ theta


def check(r):
    assert r["quad_steps"] == NOTEBOOK["quad_steps"], r["quad_steps"]
    assert r["kappa_steps"] == NOTEBOOK["kappa_steps"], r["kappa_steps"]
    assert r["best_beta"] == NOTEBOOK["best_beta"]
    assert r["rosen"] == NOTEBOOK["rosen"], r["rosen"]
    for b, value in NOTEBOOK["wash_end"].items():
        assert abs(r["wash_end"][b] - value) < 6e-5, b
    assert r["ode_rises"] == NOTEBOOK["ode_rises"], r["ode_rises"]
    assert sorted(np.round(r["cycle"], 4)) == sorted(NOTEBOOK["cycle"]), r["cycle"]


# ================================================================ sheet
def sheet():
    r = compute()
    check(r)
    eta_hb, beta_hb, eta_nag, beta_nag = r["params"]
    fig = new_figure("Momentum as a heavy ball",
                     r"$\theta'' + \gamma\theta' + \nabla L = 0$ in steps: one friction for all curvatures, "
                     r"and $\sqrt{\kappa}$ steps instead of $\kappa$")
    gs = grid(fig)

    # [0,0] formulas
    panel(fig.add_subplot(gs[0, 0]), "The heavy ball", [
        r"$\theta_{n+1} = \theta_n - \eta\nabla L + \beta(\theta_n - \theta_{n-1})$",
        r"   $\eta = h^2$,  $\beta = 1 - \gamma h$;  energy falls, loss need not",
        r"per direction: $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$",
        r"   underdamped $\Rightarrow$ $|z| = \sqrt{\beta}$ for every $\lambda$",
        r"Polyak: $\eta = 4/(\sqrt{L} + \sqrt{\mu})^2$,  $\sqrt{\beta} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}$",
        r"stable iff $\eta\lambda < 2(1 + \beta)$",
        r"Nesterov: gradient at $\theta_n + \beta(\theta_n - \theta_{n-1})$",
        r"   = extra friction $\propto$ curvature",
    ], fontsize=11.0, spacing=0.1)

    # [0,1] factors
    ax = fig.add_subplot(gs[0, 1])
    lams = np.geomspace(0.5, 120, 300)
    ax.semilogx(lams, [factor_gd(l, 2 / 101) for l in lams], color=BLUE, lw=2, label="gradient descent")
    ax.semilogx(lams, [factor_hb(l, eta_hb, beta_hb) for l in lams], color=ORANGE, lw=2, label="heavy ball (Polyak)")
    ax.semilogx(lams, [factor_nag(l, eta_nag, beta_nag) for l in lams], color=AQUA, lw=2, label="Nesterov")
    ax.axvspan(1, 100, color=MUTED, alpha=0.15)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel(r"curvature $\lambda$  ($\kappa = 100$ shaded)")
    ax.set_ylabel("|factor| per step")
    ax.set_title("Per-direction factor")
    ax.grid(True, which="both")
    ax.legend(loc="lower left", fontsize=9.5)

    # [0,2] steps vs kappa
    ax = fig.add_subplot(gs[0, 2])
    for key, label, color, marker in (("gd", "gradient descent", BLUE, "o"), ("hb", "heavy ball", ORANGE, "s"),
                                      ("nag", "Nesterov", AQUA, "^")):
        ax.loglog(r["kappas"], r["kappa_steps"][key], marker + "-", color=color, lw=2, label=label)
    ax.set_xlabel(r"condition number $\kappa$")
    ax.set_ylabel("steps to $10^{-6}$")
    ax.set_title(r"Slope 1 against slope $\frac{1}{2}$")
    ax.grid(True, which="both")
    ax.legend(loc="upper left", fontsize=9.5)

    # [1,0] beta scan
    ax = fig.add_subplot(gs[1, 0])
    finite = [(b, s) for b, s in zip(r["beta_values"], r["beta_steps"]) if s is not None]
    ax.axvspan(0, 0.653, color=ORANGE, alpha=0.12)
    ax.text(0.33, 300, "diverges:\n" + r"$\eta L > 2(1 + \beta)$", ha="center", fontsize=10.5, color=INK2)
    ax.plot([b for b, _ in finite], [s for _, s in finite], "o-", color=BLUE, lw=2)
    ax.axvline(beta_hb, color=ORANGE, ls="--", lw=1.5)
    ax.text(beta_hb - 0.01, 480, f"Polyak {beta_hb:.3f}", ha="right", fontsize=10, color=ORANGE)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 560)
    ax.set_xlabel(r"$\beta$  (Polyak's $\eta$ fixed)")
    ax.set_ylabel("steps to $10^{-6}$")
    ax.set_title(r"Choosing $\beta$ on $\kappa = 100$")
    ax.grid(True)

    # [1,1] washboard
    ax = fig.add_subplot(gs[1, 1])
    theta_line = np.linspace(-3, 7, 1000)
    ax.plot(theta_line, washboard(theta_line), color=INK, lw=2)
    for b, color in ((0.0, BLUE), (0.9, AQUA), (0.95, ORANGE)):
        end = r["wash_paths"][b][-1]
        ax.plot(end, washboard(end), "o", color=color, markersize=11, markeredgecolor=INK,
                label=f"β = {b}: ends at {end:+.2f}")
    ax.plot(6, washboard(6.0), "v", color=INK2, markersize=9, label="start θ = 6")
    ax.set_xlabel(r"$\theta$")
    ax.set_ylabel("L")
    ax.set_title("Inertia rolls over ripples")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=9)

    # [1,2] numbers
    q = r["quad_steps"]
    ro = r["rosen"]
    k = r["kappa_steps"]
    panel(fig.add_subplot(gs[1, 2]), "What the numbers say", [
        f"κ = 100: GD {q['gd']}, heavy ball {q['hb']}, Nesterov {q['nag']} steps",
        f"κ = 10⁴: GD {k['gd'][-1]:,}, heavy ball {k['hb'][-1]:,}, Nesterov {k['nag'][-1]:,}",
        f"Polyak κ = 100: η = {eta_hb:.4f}, β = {beta_hb:.4f}",
        f"best β on the grid {r['best_beta']}; every β < 0.653 diverges",
        f"Rosenbrock to 1e-8: GD {ro['gd']:,}, HB(0.95) {ro['hb95']}, NAG(0.95) {ro['nag95']}",
        f"continuous heavy ball: loss rose in {r['ode_rises'][0]:,} of 10,000 steps,",
        f"   energy in {r['ode_rises'][1]}",
        "convex piecewise quadratic: tuned heavy ball cycles",
        "   through " + ", ".join(f"{v:.2f}" for v in sorted(r["cycle"])) + "; Nesterov converges",
    ], fontsize=10.4, spacing=0.087)

    _save(fig, folder=DYNAMICS / "img", name="02_momentum_as_a_heavy_ball.png")


if __name__ == "__main__":
    sheet()
