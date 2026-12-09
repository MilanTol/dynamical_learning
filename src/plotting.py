
from src.base import *

import numpy as np
import jax

def draw_network(g, W, pos=None, out_idx=None, min_rel=0.02):
    """Draw W as a directed graph on axes g. Arrow b -> a for W[a, b], opacity ~ |W|/max|W|."""
    from matplotlib.patches import FancyArrowPatch
    W = np.asarray(W); N = W.shape[0]
    if pos is None:
        ang = 2 * np.pi * np.arange(N) / N
        pos = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    pos = np.asarray(pos)
    wmax = np.abs(W).max() + 1e-12

    for a_ in range(N):
        for b_ in range(N):
            w = W[a_, b_]
            if a_ == b_ or abs(w) < min_rel * wmax:
                continue
            g.add_patch(FancyArrowPatch(
                pos[b_], pos[a_], arrowstyle="-|>", mutation_scale=10, lw=1.2,
                connectionstyle="arc3,rad=0.15",
                color="tab:red" if w > 0 else "tab:blue",
                alpha=float(abs(w) / wmax), shrinkA=7, shrinkB=7))

    out = np.atleast_1d(out_idx) if out_idx is not None else []
    edge = ["k" if i in out else "none" for i in range(N)]
    g.scatter(pos[:, 0], pos[:, 1], s=120, c="lightgray",
              edgecolors=edge, linewidths=2, zorder=3)
    if N <= 30:
        for i in range(N):
            g.text(*pos[i], str(i), ha="center", va="center", fontsize=7, zorder=4)

    pad = 0.15 * (pos.max() - pos.min())
    g.set_xlim(pos[:, 0].min() - pad, pos[:, 0].max() + pad)
    g.set_ylim(pos[:, 1].min() - pad, pos[:, 1].max() + pad)
    g.set_aspect("equal"); g.axis("off")
    g.set_title(f"weights (max |W| = {wmax:.3g})")


def plot_progress(sys, w, ts, task, epoch=None, cost=None, x=None,
                  out_idx=None, target=None, pos=None, min_rel=0.02,
                  path="figures/progress_{epoch:04d}.png"):
    """Snapshot of current trajectories (left) and weight graph (right).

    x     : precomputed free trajectory (T, N) for these weights. If None,
            simulate(sys, w, ts, task) is run. Pass xF from the training
            loop to avoid the extra simulation.
    path  : may contain {epoch}; use a fixed name to overwrite one file
            (live view), or keep {epoch} to keep a series.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if x is None:
        x = simulate(sys, w, ts, task)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))

    a = ax[0]
    a.plot(ts, x, lw=0.8, alpha=0.6)
    if out_idx is not None:
        a.plot(ts, x[:, out_idx], "k", lw=2, label="output")
    if target is not None:
        a.plot(ts, jax.vmap(target)(ts), "r--", lw=2, label="target")
    if out_idx is not None or target is not None:
        a.legend()
    title = "trajectories"
    if epoch is not None: title += f", epoch {epoch}"
    if cost is not None:  title += f", cost {float(cost):.4g}"
    a.set(title=title, xlabel="t")

    if np.ndim(w) == 2:
        draw_network(ax[1], w, pos, out_idx, min_rel)
    else:
        ax[1].axis("off")

    plt.tight_layout()
    plt.savefig(path.format(epoch=epoch if epoch is not None else 0), dpi=120)
    plt.close(fig)


def plot_results(sys, w_init, w_final, ts, task, hist, out_idx=None, target=None,
                 pos=None, min_rel=0.02, path="figures/results.png"):
    """Plot training diagnostics as a 2x2 figure and save it to disk.

    Panels:
      [0,0] cost history vs. epoch (log y-axis)
      [0,1] free trajectories of all nodes with the initial weights
      [1,0] free trajectories of all nodes with the trained weights
      [1,1] network graph of the trained weights (see `draw_network`),
            drawn only if the weights are a 2D array

    Parameters
    ----------
    sys, w_init, w_final, ts, task, hist, out_idx, target, path
        As before.
    pos : array, shape (N, 2), optional
        Node coordinates for the graph panel. Default: unit circle.
    min_rel : float, default 0.02
        Arrows with |W| < min_rel * max|W| are skipped.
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
        a.set(title=f"trajectories {name} training", xlabel="t")
        if out_idx is not None or target is not None:
            a.legend()

    if w_final.ndim == 2:
        draw_network(ax[1, 1], w_final, pos, out_idx, min_rel)
    else:
        ax[1, 1].axis("off")

    plt.tight_layout(); plt.savefig(path, dpi=120)
    plt.close(fig)