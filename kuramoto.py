
from src.base import *
from src.supervisors import gradient_supervisor, forward_supervisor
from src.plotting import plot_results


"""
kuramoto network with non reciprocal weights
"""

import jax.numpy as jnp

def F(x, W, t, inp):
    # Kuramoto: dθ_a/dt = ω_a + Σ_b K_ab sin(θ_b - θ_a)
    # x: (N,) phases θ, W: (N, N) coupling K, inp: (N,) frequencies ω
    dtheta = x[None, :] - x[:, None]          # dtheta[a, b] = θ_b - θ_a
    return inp + (W * jnp.sin(dtheta)).sum(axis=1)

N = 4
key = jax.random.PRNGKey(0)

system = System(F=F, w0=0.1 * jax.random.normal(key, (N, N)), x0=jnp.zeros(N))

target = lambda t: 0.5 * jnp.sin(2 * t - 0.5)
task = Task(
    inp=lambda t: jnp.zeros(N).at[0].set(jnp.sin(2 * t)),   # drive node 0
    cost=lambda x, t: 0.5 * (x[N - 1] - target(t)) ** 2,    # match at node N-1
)

ts = jnp.linspace(0, 10, 1000)
out_mask = jnp.zeros(N).at[N - 1].set(1.0)
supervisors = {"gradient": gradient_supervisor(), "forward": forward_supervisor(out_mask)}

# check: contrastive update vs. true gradient, per supervisor
xF = simulate(system, system.w0, ts, task)
g_t = -true_gradient(system, system.w0, ts, task)
for name, sup in supervisors.items():
    xC = sup(system, system.w0, ts, task, xF, 1e-3)
    g_c = contrastive_update(system, system.w0, xF, xC, ts, task, 1e-3)
    cos = jnp.vdot(g_c, g_t) / (jnp.linalg.norm(g_c) * jnp.linalg.norm(g_t))
    print(f"{name:9s} cosine(contrastive, -true grad) = {float(cos):+.3f}")

# swap supervisor here
w, hist = train(system, 
                task, 
                supervisors["forward"], 
                ts,
                eta=0.1,
                alpha=0.2,
                epochs=500,
                log_every=20
                )

plot_results(system, system.w0, w, ts, task, hist, out_idx=N - 1, target=target,
                path = "figures/kuramoto.png")