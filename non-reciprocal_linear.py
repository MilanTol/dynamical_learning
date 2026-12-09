
from src.base import *
from src.train import train
from src.supervisors import gradient_supervisor, forward_supervisor
from src.plotting import plot_results


"""
Linear network with non reciprocal weights
"""


# System construction

def F(x, W, t, inp):                       # dx/dt = -x + W x + input
    return -x + W @ x + inp

N = 4
seed = 1
key = jax.random.PRNGKey(seed)
w0 = 0.1 * jax.random.normal(key, (N, N))
system = System(F=F, w0=w0, x0=jnp.zeros(N))

ts = jnp.linspace(0, 10, 1000)

# Construction of some inputs + targets

input_sin = lambda t: 0.5 * jnp.sin(2*t)
target_sin = lambda t: 0.5 * jnp.sin(2 * t - 1)

input_quadratic = lambda t: 0.5*t**2 * jnp.exp(-t / 10)
target_quadratic = lambda t: 0.1*t**2 * jnp.exp(-t / 5)


# Task construction

input = input_sin
target = target_sin

task = Task(
    inp=lambda t: jnp.zeros(N).at[0].set(input(t)),   # drive node 0
    cost=lambda x, t: ( x[N - 1] - target(t) )**2,    # match at node N-1
)

# supervisors construction

out_mask = jnp.zeros(N).at[N - 1].set(1.0)
supervisors = {"gradient": gradient_supervisor(), "forward": forward_supervisor(out_mask)}


# training

w, hist = train(system, 
                task, 
                supervisors["forward"], 
                ts,
                eta=1e-3,
                alpha=0.1,
                epochs=300,
                log_every=20,
                snap_every=50,
                snap_kwargs=dict(out_idx=N-1, target=target)
                )


# plotting

plot_results(system, system.w0, w, ts, task, hist, out_idx=N-1, target=target,
                path = "figures/nonreciprocal_linear.png")