
from src.base import *

def plot_results(sys, w_init, w_final, ts, task, hist, out_idx=None, target=None,
                 pos=None, min_rel=0.02, path="figures/results.png"):
    """Plot training diagnostics as a 2x2 figure and save it to disk.

    Panels:
      [0,0] cost history vs. epoch (log y-axis)
      [0,1] free trajectories of all nodes with the initial weights
      [1,0] free trajectories of all nodes with the trained weights
      [1,1] network graph of the trained weights: one arrow per nonzero
            W[a, b], drawn from node b to node a, with opacity proportional
            to |W[a, b]| / max|W| (only if the weights are a 2D array)

    Parameters
    ----------
    sys, w_init, w_final, ts, task, hist, out_idx, target, path
        As before.
    pos : array, shape (N, 2), optional
        Node coordinates for the graph panel. If None, nodes are placed on
        a unit circle.
    min_rel : float, default 0.02
        Arrows with |W| < min_rel * max|W| are skipped (speeds up drawing
        and removes clutter for dense matrices).

    Notes
    -----
    - Arrow b -> a means "b drives a", matching the convention
      dx_a/dt ~ sum_b W[a, b] ...
    - Positive weights are red, negative weights blue; opacity encodes
      magnitude only. Self-connections (diagonal) are not drawn.
    - Reciprocal pairs (a->b and b->a) are drawn as curved arrows on
      opposite sides so they do not overlap.
    - Output nodes (if `out_idx` is given) are outlined in black.
    - Drawing is O(N^2) patches; for large N raise `min_rel`.
    """
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch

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

    if w_final.ndim == 2:                                     # weights as network graph
        W = np.asarray(w_final)
        N = W.shape[0]
        if pos is None:
            ang = 2 * np.pi * np.arange(N) / N
            pos = np.stack([np.cos(ang), np.sin(ang)], axis=1)
        pos = np.asarray(pos)

        g = ax[1, 1]
        wmax = np.abs(W).max() + 1e-12
        node_r = 0.05 * (pos.max() - pos.min())               # for arrow shrink
        shrink = 7                                            # points

        for a_ in range(N):
            for b_ in range(N):
                w = W[a_, b_]
                if a_ == b_ or abs(w) < min_rel * wmax:
                    continue
                g.add_patch(FancyArrowPatch(
                    pos[b_], pos[a_],                         # b drives a
                    arrowstyle="-|>", mutation_scale=10, lw=1.2,
                    connectionstyle="arc3,rad=0.15",
                    color="tab:red" if w > 0 else "tab:blue",
                    alpha=float(abs(w) / wmax),
                    shrinkA=shrink, shrinkB=shrink,
                ))

        edge = ["k" if (out_idx is not None and i in np.atleast_1d(out_idx)) else "none"
                for i in range(N)]
        g.scatter(pos[:, 0], pos[:, 1], s=120, c="lightgray",
                  edgecolors=edge, linewidths=2, zorder=3)
        if N <= 30:
            for i in range(N):
                g.text(*pos[i], str(i), ha="center", va="center", fontsize=7, zorder=4)

        pad = 0.15 * (pos.max() - pos.min())
        g.set_xlim(pos[:, 0].min() - pad, pos[:, 0].max() + pad)
        g.set_ylim(pos[:, 1].min() - pad, pos[:, 1].max() + pad)
        g.set_aspect("equal"); g.axis("off")
        g.set_title(f"trained weights (max |W| = {wmax:.3g})")

    plt.tight_layout(); plt.savefig(path, dpi=120)
    plt.close(fig)