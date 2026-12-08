
from src.base import *

def plot_results(sys, w_init, w_final, ts, task, hist, out_idx=None, target=None,
                 path="results.png"):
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