"""
Minimal pipeline for contrastive learning in tunable dynamical systems
(Stern et al., arXiv:2603.26969).

Local rule (Eq. 12):   dw_i = (alpha/eta) * integral dt (x_C - x_F) . dF/dw_i
Plug in your own: dynamics F, task (inputs + cost), supervisor (nudge n(t)).
"""
from dataclasses import dataclass
from typing import Callable
import jax
import jax.numpy as jnp


# ---------- 1. Building blocks you swap out ----------------------------------
@dataclass
class System:
    F: Callable          # F(x, w, t, inp) -> dx/dt   (any ODE, non-reciprocal is fine)
    w0: jnp.ndarray      # initial tunable DOFs (any shape)
    x0: jnp.ndarray      # initial physical DOFs


@dataclass
class Task:
    inp: Callable        # inp(t) -> external input, same shape as x
    cost: Callable       # c(x, t) -> scalar instantaneous cost


# ---------- 2. Core machinery (reused for every system) ---------------------
def simulate(sys, w, ts, task, nudge=None):
    """Euler integration. nudge: None, a (T, N) array, or a callable (t, x) -> (N,)."""
    dt = ts[1] - ts[0]

    if nudge is None:
        nudge_fn = lambda k, t, x: 0.0
    elif callable(nudge):
        nudge_fn = lambda k, t, x: nudge(t, x)
    else:
        nudge_fn = lambda k, t, x: nudge[k]          # array: index by step

    def step(x, kt):
        k, t = kt
        dx = sys.F(x, w, t, task.inp(t)) + nudge_fn(k, t, x)
        return x + dt * dx, x

    _, xs = jax.lax.scan(step, sys.x0, (jnp.arange(len(ts)), ts))
    return xs


def contrastive_update(sys, w, xF, xC, ts, task, eta):
    """(1/eta) * int dt (xC - xF) . dF/dw, evaluated along the free trajectory."""
    dt = ts[1] - ts[0]

    def per_step(x, d, t):
        _, vjp = jax.vjp(lambda w_: sys.F(x, w_, t, task.inp(t)), w)
        return vjp(d)[0]

    return jax.vmap(per_step)(xF, xC - xF, ts).sum(0) * dt / eta


def true_gradient(sys, w, ts, task):
    """Exact dC/dw by autodiff, for sanity-checking the contrastive update."""
    dt = ts[1] - ts[0]
    C = lambda w_: jax.vmap(task.cost)(simulate(sys, w_, ts, task), ts).sum() * dt
    return jax.grad(C)(w)


def train(sys: System,
          task: Task,
          supervisor: Callable, 
          ts, 
          eta=1e-3, 
          alpha=1e-1, 
          epochs=300, 
          log_every=50
):
    """Train system parameters with contrastive (coupled) learning.

    Each epoch runs two trajectories of the system: a free one, and a
    nudged ("clamped") one in which the supervisor weakly pushes the
    output toward the task target with strength `eta`. The parameter
    update is built from the contrast between the two trajectories.

    Parameters
    ----------
    sys : System
        System being trained. Must expose the initial parameters `sys.w0`
        and be accepted by `simulate` and `contrastive_update`.
    task : Task
        Task definition. Must provide `task.cost(x, t)`, the instantaneous
        cost of state `x` at time `t`.
    supervisor : Callable
        `supervisor(sys, w, ts, task, xF, eta) -> xC`. Returns the nudged
        trajectory given the free trajectory `xF` and nudge strength `eta`.
    ts : array-like, shape (T,)
        Uniformly spaced time grid. The step is taken as `dt = ts[1] - ts[0]`,
        so non-uniform grids give a wrong cost integral.
    eta : float, default 1e-3
        Nudge strength passed to the supervisor and to `contrastive_update`.
        Should be small, since the contrastive estimator is only exact as
        eta -> 0.
    alpha : float, default 1e-1
        Learning rate applied to the contrastive update.
    epochs : int, default 300
        Number of training iterations (full-batch, one task instance each).
    log_every : int, default 50
        Print the epoch and cost every `log_every` epochs.

    Returns
    -------
    w : pytree / array
        Trained parameters after `epochs` updates, same structure as `sys.w0`.
    hist : list[float], length `epochs`
        Task cost of the free trajectory at each epoch, computed *before*
        that epoch's update. The cost is integrated as
        `sum_t task.cost(xF[t], ts[t]) * dt` (left Riemann sum).

    Notes
    -----
    - The update is `w <- w + alpha * contrastive_update(...)`, so the sign
      convention (descent vs. ascent) must be built into `contrastive_update`.
    - `hist` is the cost of the free state only. The nudged trajectory `xC`
      is used for the update, not for logging.
    """
    
    w, dt, hist = sys.w0, ts[1] - ts[0], []
    for e in range(epochs):
        xF = simulate(sys, w, ts, task)
        xC = supervisor(sys, w, ts, task, xF, eta)
        w = w + alpha * contrastive_update(sys, w, xF, xC, ts, task, eta)
        cost = float(jax.vmap(task.cost)(xF, ts).sum() * dt)
        hist.append(cost)
        if e % log_every == 0:
            print(f"epoch {e:4d}  cost {cost:.5f}")
    return w, hist

