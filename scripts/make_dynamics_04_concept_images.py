#!/usr/bin/env python3
"""Concept sheet for 04_dynamics/04_diffusion_models.ipynb.

Retrains the notebook's score network (same data, seeds and schedule as section 4.3) and recomputes
every number on the sheet: the training loss, the score errors of 4.3, the sample quality of 4.4,
the step counts of Solution 3, the memorization check of Solution 5(a) and the likelihood at the
center of the ring from Solution 6. The training is CPU numpy with fixed seeds and reproduces the
notebook's printed values exactly in both environments; they are the NOTEBOOK constants below,
copied because committed notebooks carry no outputs: update them when the notebook's printed
numbers change.

Writes 04_dynamics/img/04_diffusion_models.png. Runs in about a minute (it retrains the network).

Run from anywhere:  python scripts/make_dynamics_04_concept_images.py
"""
import numpy as np

from viz_style import (REPO, INK, INK2, MUTED, BLUE, ORANGE, AQUA, new_figure, grid, panel)
from viz_style import save as _save

DYNAMICS = REPO / "04_dynamics"

# Values printed by the notebook.
NOTEBOOK = {
    "loss": (1.867, 1.057),
    "score_errors": {0.02: 0.188, 0.05: 0.202, 0.1: 0.129, 0.3: 0.110, 1.0: 0.074, 3.0: 0.049},
    "quality": {"learned score, reverse SDE": (0.943, 0.167), "learned score, flow ODE": (0.957, 0.150),
                "data": (0.988, 0.151)},
    "ode_25_steps": 0.959,
    "memorize_median": 0.0087,
    "center_log_density": (-45.501, -13.159),
}

T_END = 6.0
N_MODES, RADIUS, SPREAD = 8, 2.0, 0.15
CENTERS = RADIUS * np.column_stack([np.cos(2 * np.pi * np.arange(N_MODES) / N_MODES),
                                    np.sin(2 * np.pi * np.arange(N_MODES) / N_MODES)])
FREQUENCIES = np.arange(1, 5)


def sample_data(n, rng):
    return CENTERS[rng.integers(0, N_MODES, n)] + SPREAD * rng.normal(size=(n, 2))


def alpha(t):
    return np.exp(-np.asarray(t) / 2)


def sigma(t):
    return np.sqrt(1 - np.exp(-np.asarray(t)))


def exact_score(x, t, centers=CENTERS, spread=SPREAD):
    a = alpha(t)
    variance = a ** 2 * spread ** 2 + 1 - a ** 2
    offsets = x[:, None, :] - a * centers[None]
    log_w = -np.sum(offsets ** 2, axis=2) / (2 * variance)
    log_w -= log_w.max(axis=1, keepdims=True)
    w = np.exp(log_w)
    w /= w.sum(axis=1, keepdims=True)
    return np.sum(w[:, :, None] * (-offsets / variance), axis=1)


def mixture_log_density(x, t):
    a = alpha(t)
    variance = a ** 2 * SPREAD ** 2 + 1 - a ** 2
    squared = np.sum((x[:, None, :] - a * CENTERS[None]) ** 2, axis=2)
    terms = -squared / (2 * variance) - np.log(2 * np.pi * variance) - np.log(N_MODES)
    top = terms.max(axis=1, keepdims=True)
    return (top + np.log(np.exp(terms - top).sum(axis=1, keepdims=True)))[:, 0]


def network_input(x, t):
    scaled = t[:, None] / T_END
    return np.concatenate([x, scaled, np.log(t[:, None]) / 4, np.sin(np.pi * FREQUENCIES * scaled),
                           np.cos(np.pi * FREQUENCIES * scaled)], axis=1)


def silu(z):
    return z / (1 + np.exp(-z))


def silu_derivative(z):
    s = 1 / (1 + np.exp(-z))
    return s * (1 + z * (1 - s))


def init_network(rng, hidden=128, inputs=12):
    return {"W1": rng.normal(size=(inputs, hidden)) * np.sqrt(2 / inputs), "b1": np.zeros(hidden),
            "W2": rng.normal(size=(hidden, hidden)) * np.sqrt(2 / hidden), "b2": np.zeros(hidden),
            "W3": rng.normal(size=(hidden, 2)) * 0.1 / np.sqrt(hidden), "b3": np.zeros(2)}


def forward(p, u):
    z1 = u @ p["W1"] + p["b1"]
    a1 = silu(z1)
    z2 = a1 @ p["W2"] + p["b2"]
    a2 = silu(z2)
    return a2 @ p["W3"] + p["b3"], (u, z1, a1, z2, a2)


def backward(p, cache, d_out):
    u, z1, a1, z2, a2 = cache
    g = {"W3": a2.T @ d_out, "b3": d_out.sum(axis=0)}
    d2 = (d_out @ p["W3"].T) * silu_derivative(z2)
    g["W2"], g["b2"] = a1.T @ d2, d2.sum(axis=0)
    d1 = (d2 @ p["W2"].T) * silu_derivative(z1)
    g["W1"], g["b1"] = u.T @ d1, d1.sum(axis=0)
    return g


def learned_score(p, x, t):
    times = np.full(len(x), t) if np.ndim(t) == 0 else t
    return -forward(p, network_input(x, times))[0] / sigma(t)


def train(steps=12_000, batch=256, lr=2e-3, seed=0, t_min=1e-3):
    rng = np.random.default_rng(seed)
    p = init_network(rng)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    losses = []
    for step in range(1, steps + 1):
        x0 = sample_data(batch, rng)
        t = np.exp(rng.uniform(np.log(t_min), np.log(T_END), batch))
        noise = rng.normal(size=(batch, 2))
        out, cache = forward(p, network_input(alpha(t)[:, None] * x0 + sigma(t)[:, None] * noise, t))
        residual = out - noise
        losses.append(np.mean(np.sum(residual ** 2, axis=1)))
        g = backward(p, cache, 2 * residual / batch)
        lr_now = lr * min(1.0, step / 500) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / steps)))
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
            p[k] = p[k] - lr_now * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
    return p, np.array(losses)


def reverse_sde_sample(score, n, steps, rng, t_end=0.02):
    x = rng.normal(size=(n, 2))
    times = np.linspace(T_END, t_end, steps + 1)
    for i in range(steps):
        t, dt = times[i], times[i] - times[i + 1]
        x = x + (x / 2 + score(x, t)) * dt + np.sqrt(dt) * rng.normal(size=x.shape)
    return (x + sigma(t_end) ** 2 * score(x, t_end)) / alpha(t_end)


def flow_ode_sample(score, n, steps, rng, t_end=0.02, keep_path=False):
    x = rng.normal(size=(n, 2))
    times = np.linspace(T_END, t_end, steps + 1)
    velocity = lambda x, t: x / 2 + 0.5 * score(x, t)
    path = [x.copy()]
    for i in range(steps):
        t, dt = times[i], times[i] - times[i + 1]
        k1 = velocity(x, t)
        k2 = velocity(x + dt / 2 * k1, t - dt / 2)
        k3 = velocity(x + dt / 2 * k2, t - dt / 2)
        k4 = velocity(x + dt * k3, t - dt)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        path.append(x.copy())
    x = (x + sigma(t_end) ** 2 * score(x, t_end)) / alpha(t_end)
    return (x, np.array(path)) if keep_path else x


def quality(x):
    d = np.linalg.norm(x[:, None] - CENTERS[None], axis=2)
    nearest = d.argmin(axis=1)
    return np.mean(d.min(axis=1) < 3 * SPREAD), np.sqrt(np.mean(np.sum((x - CENTERS[nearest]) ** 2, axis=1) / 2))


def log_density_by_flow(score, x, t_end=0.02, steps=200, h=1e-4):
    velocity = lambda x, t: -0.5 * x - 0.5 * score(x, t)

    def divergence(x, t):
        total = np.zeros(len(x))
        for j in range(2):
            e = np.zeros(2)
            e[j] = h
            total += (velocity(x + e, t)[:, j] - velocity(x - e, t)[:, j]) / (2 * h)
        return total

    times = np.linspace(t_end, T_END, steps + 1)
    acc = np.zeros(len(x))
    for i in range(steps):
        t, dt = times[i], times[i + 1] - times[i]
        k1, d1 = velocity(x, t), divergence(x, t)
        k2, d2 = velocity(x + dt / 2 * k1, t + dt / 2), divergence(x + dt / 2 * k1, t + dt / 2)
        k3, d3 = velocity(x + dt / 2 * k2, t + dt / 2), divergence(x + dt / 2 * k2, t + dt / 2)
        k4, d4 = velocity(x + dt * k3, t + dt), divergence(x + dt * k3, t + dt)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        acc += dt / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
    return -0.5 * np.sum(x ** 2, axis=1) - np.log(2 * np.pi) + acc


# ================================================================ compute
def compute():
    r = {}
    p, losses = train()
    r["losses"] = losses
    r["loss"] = (losses[:100].mean(), losses[-500:].mean())
    rng = np.random.default_rng(5)
    r["score_errors"] = {}
    for t in NOTEBOOK["score_errors"]:
        x = alpha(t) * sample_data(4000, rng) + sigma(t) * rng.normal(size=(4000, 2))
        exact = exact_score(x, t)
        r["score_errors"][t] = np.linalg.norm(learned_score(p, x, t) - exact) / np.linalg.norm(exact)
    learned = lambda x, t: learned_score(p, x, t)
    r["samples"] = {"data": sample_data(4000, np.random.default_rng(2))}
    r["samples"]["learned score, reverse SDE"] = reverse_sde_sample(learned, 4000, 500, np.random.default_rng(1))
    r["samples"]["learned score, flow ODE"] = flow_ode_sample(learned, 4000, 100, np.random.default_rng(1))
    r["quality"] = {k: quality(v) for k, v in r["samples"].items()}
    r["ode_25_steps"] = quality(flow_ode_sample(learned, 4000, 25, np.random.default_rng(1)))[0]
    r["flow_paths"] = flow_ode_sample(learned, 300, 100, np.random.default_rng(7), keep_path=True)

    tiny = sample_data(16, np.random.default_rng(17))
    copies = flow_ode_sample(lambda x, t: exact_score(x, t, centers=tiny, spread=1e-3), 2000, 100, np.random.default_rng(1))
    r["memorize_median"] = np.median(np.min(np.linalg.norm(copies[:, None] - tiny[None], axis=2), axis=1))
    center = np.array([[0.0, 0.0]])
    r["center_log_density"] = (mixture_log_density(center, 0.02)[0], log_density_by_flow(learned, center.copy())[0])
    return r


def check(r):
    for got, want in zip(r["loss"], NOTEBOOK["loss"]):
        assert abs(got - want) < 6e-4
    for t, value in NOTEBOOK["score_errors"].items():
        assert abs(r["score_errors"][t] - value) < 6e-4, t
    for name, (near, spread) in NOTEBOOK["quality"].items():
        assert abs(r["quality"][name][0] - near) < 6e-4 and abs(r["quality"][name][1] - spread) < 6e-4, name
    assert abs(r["ode_25_steps"] - NOTEBOOK["ode_25_steps"]) < 6e-4
    assert abs(r["memorize_median"] - NOTEBOOK["memorize_median"]) < 6e-5
    for got, want in zip(r["center_log_density"], NOTEBOOK["center_log_density"]):
        assert abs(got - want) < 6e-4


# ================================================================ sheet
def sheet():
    r = compute()
    check(r)
    fig = new_figure("Diffusion models",
                     "Learn the score by predicting the added noise, then run the diffusion backward "
                     "from N(0, I): eight Gaussians generated by a numpy network")
    gs = grid(fig)

    # [0,0] formulas
    panel(fig.add_subplot(gs[0, 0]), "The recipe", [
        r"forward: $x_t = \alpha_t x_0 + \sigma_t\varepsilon$,  $\alpha_t = e^{-t/2}$,  $\sigma_t^2 = 1 - e^{-t}$",
        r"train: minimize $\|\varepsilon_\theta(x_t, t) - \varepsilon\|^2$",
        r"   score $s_\theta = -\varepsilon_\theta/\sigma_t$  (posterior mean of $-\varepsilon/\sigma_t$)",
        r"   $t$ log-uniform in $[10^{-3}, 6]$: effort where the score is hard",
        r"sample: reverse SDE $dX = [-\frac{1}{2}X - s_\theta]dt + d\bar{W}$",
        r"   or flow ODE $x' = -\frac{1}{2}x - \frac{1}{2}s_\theta$  (RK4)",
        r"finish: Tweedie $\hat{x}_0 = (x_t - \sigma_t\varepsilon_\theta)/\alpha_t$",
        r"likelihood: $\ln p = \ln p_T + \int \nabla\cdot v\, dt$",
    ], fontsize=10.5, spacing=0.1)

    # [0,1] score error
    ax = fig.add_subplot(gs[0, 1])
    times = list(r["score_errors"])
    ax.semilogx(times, [r["score_errors"][t] for t in times], "o-", color=ORANGE, lw=2.2)
    ax.set_xlabel("noise level t (log scale)")
    ax.set_ylabel(r"$|s_\theta - s| / |s|$")
    ax.set_title("Learned vs exact score: hardest at small t")
    ax.set_ylim(0, 0.25)
    ax.grid(True, which="both")

    # [0,2] training loss
    ax = fig.add_subplot(gs[0, 2])
    window = 200
    smoothed = np.convolve(r["losses"], np.ones(window) / window, mode="valid")
    ax.plot(r["losses"], color=MUTED, lw=0.4, alpha=0.6)
    ax.plot(np.arange(window - 1, len(r["losses"])), smoothed, color=BLUE, lw=2)
    ax.set_ylim(0, 2.5)
    ax.set_xlabel("training step")
    ax.set_ylabel(r"$\|\varepsilon_\theta - \varepsilon\|^2$")
    ax.set_title("The loss levels off far above zero")
    ax.grid(True)

    # [1,0] samples
    sub = gs[1, 0].subgridspec(1, 2, wspace=0.08)
    for k, name in enumerate(("data", "learned score, flow ODE")):
        ax = fig.add_subplot(sub[0, k])
        x = r["samples"][name]
        ax.scatter(x[:, 0], x[:, 1], s=1.5, alpha=0.4, color=BLUE)
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("data" if k == 0 else "generated (flow ODE)", fontsize=11)

    # [1,1] flow paths
    ax = fig.add_subplot(gs[1, 1])
    ends, paths = r["flow_paths"]
    for k in range(paths.shape[1]):
        ax.plot(paths[:, k, 0], paths[:, k, 1], color=ORANGE, lw=0.4, alpha=0.45)
    ax.scatter(paths[0, :, 0], paths[0, :, 1], s=4, color=INK2)
    ax.scatter(ends[:, 0], ends[:, 1], s=5, color=BLUE)
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-3.2, 3.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Flow ODE paths: noise (gray) to data (blue)")

    # [1,2] numbers
    q = r["quality"]
    panel(fig.add_subplot(gs[1, 2]), "What the numbers say", [
        f"loss {r['loss'][0]:.3f} → {r['loss'][1]:.3f}: the floor is the noise's uncertainty",
        "samples within 3 sd of a mode (spread per coordinate):",
        f"   data {q['data'][0]:.3f} ({q['data'][1]:.3f}),  reverse SDE {q['learned score, reverse SDE'][0]:.3f} "
        f"({q['learned score, reverse SDE'][1]:.3f})",
        f"   flow ODE {q['learned score, flow ODE'][0]:.3f} ({q['learned score, flow ODE'][1]:.3f});  "
        f"25 RK4 steps already {r['ode_25_steps']:.3f}",
        f"exact score of 16 points: median distance to a",
        f"   training point {r['memorize_median']:.4f}: a perfect score memorizes",
        f"log density at the ring's center: true {r['center_log_density'][0]:.1f},",
        f"   learned model {r['center_log_density'][1]:.1f}: too much mass between modes",
    ], fontsize=10.4, spacing=0.09)

    _save(fig, folder=DYNAMICS / "img", name="04_diffusion_models.png")


if __name__ == "__main__":
    sheet()
