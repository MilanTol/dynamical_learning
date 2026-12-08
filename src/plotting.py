
from src.base import *

def plot_results(sys, w_init, w_final, ts, task, hist, out_idx=None, target=None,
                 path="figures/results.png"):
    """Plot training diagnostics as a 2x2 figure and save it to disk.

    Panels:
      [0,0] cost history vs. epoch (log y-axis)
      [0,1] free trajectories of all nodes with the initial weights
      [1,0] free trajectories of all nodes with the trained weights
      [1,1] heatmap of w_final - w_init (only if the weights are a 2D array)

    In both trajectory panels, the output nodes (if `out_idx` is given) are
    overlaid in black and the target (if given) as a red dashed line.

    Parameters
    ----------
    sys : System
        System passed to `simulate`.
    w_init : array
        Weights before training. Must be a 2D array for the heatmap panel
        to be drawn; otherwise that panel is left empty.
    w_final : array
        Weights after training. Same shape as `w_init`.
    ts : array-like, shape (T,)
        Time grid used for both simulations and the x-axis.
    task : Task
        Task passed to `simulate`.
    hist : sequence of float, length epochs
        Cost per epoch, as returned by `train`. Must be positive, since
        the y-axis is log-scaled.
    out_idx : int or array-like of int, optional
        Index/indices of the output node(s) in the state. Used as
        `x[:, out_idx]`, so the state is assumed to have shape (T, N).
        If None, no output overlay is drawn.
    target : Callable, optional
        Scalar function `target(t)` returning the desired output at time t.
        Evaluated with `jax.vmap(target)(ts)`, so it must be jax-traceable,
        and its output shape should match `x[:, out_idx]`. If None, no
        target is drawn.
    path : str, default "figures/results.png"
        Output file. The parent directory must already exist.

    Returns
    -------
    None
        The figure is written to `path` (dpi=120). The Agg backend is
        forced, so nothing is shown interactively.

    Notes
    -----
    - Calls `matplotlib.use("Agg")` inside the function, which sets the
      backend globally for the process, and re-simulates both `w_init` and
      `w_final`, so it costs two extra `simulate` calls.
    - If neither `out_idx` nor `target` is given, `a.legend()` has no
      labeled artists and matplotlib emits a warning.
    """
    
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
 
    x0 = simulate(sys, w_init, ts, task)
    x1 = simulate(sys, w_final, ts, task)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
 
    ax[0, 0].plot(hist); ax[0, 0].set(title="cost", xlabel="epoch", yscale="log")
 
    for a, x, name in [(ax[0, 1], x0, "before"), (ax[1, 0], x1, "after")]:
        a.plot(ts, x, lw=0.8, alpha=0.6)                      # all nodes
        if out_idx is not None:
            a.plot(ts, x[:, out_idx], "k", lw=2, label="output")
        if target is not None:
            a.plot(ts, jax.vmap(target)(ts), "r--", lw=2, label="target")
        a.set(title=f"trajectories {name} training", xlabel="t"); a.legend()
 
    if w_init.ndim == 2:                                      # weight change as heatmap
        im = ax[1, 1].imshow(w_final - w_init, cmap="coolwarm")
        ax[1, 1].set(title="w_final - w_init"); fig.colorbar(im, ax=ax[1, 1])
    plt.tight_layout(); plt.savefig(path, dpi=120)
    plt.close()