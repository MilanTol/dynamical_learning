from .base import *
from .plotting import plot_progress

def train(sys: System,
          task: Task,
          supervisor: Callable, 
          ts, 
          eta=1e-3, 
          alpha=1e-1, 
          epochs=300, 
          log_every=50,
          snap_every=None,
          snap_kwargs=None,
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
    plot_every : int, default None
        Plot the network and target versus input every 'plot_every' epochs.
    snap_kwargs :
        kwargs for plotting.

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
    for e in range(epochs+1):
        xF = simulate(sys, w, ts, task)
        xC = supervisor(sys, w, ts, task, xF, eta)
        w = w + alpha * contrastive_update(sys, w, xF, xC, ts, task, eta)
        cost = float(jax.vmap(task.cost)(xF, ts).sum() * dt)
        hist.append(cost)

        if e % log_every == 0:
            print(f"epoch {e:4d}  cost {cost:.5f}")
            
        if snap_every and e % snap_every == 0:
            plot_progress(sys, w, ts, task, epoch=e, cost=cost, x=xF, **(snap_kwargs or {}))
            
    return w, hist

