import jax
import jax.numpy as jnp

from src.base import simulate

# A supervisor returns the clamped trajectory: sup(sys, w, ts, task, xF, eta) -> xC.


def forward_supervisor(out_mask):
    """
    Nudge only output nodes along -dc/dx; physics propagates it.
    Causal/local but only approximates the gradient.
    """
    # simulating gives xC_a(t) = xF_a(t) + int dt S_aO(t', t) n_0(t') dt'
    
    def sup(sys, w, ts, task, xF, eta):
        n = -jax.vmap(jax.grad(task.cost))(xF, ts) * out_mask
        return simulate(sys, w, ts, task, nudge=eta*n)
    return sup


def gradient_supervisor():
    """
    x_C = x_F - eta * r  (Eq. 14). Exact gradient descent, but needs the
    non-local signal matrix (here via autodiff), so it's a reference baseline.
    """
    def sup(sys, w, ts, task, xF, eta):
        dt = ts[1] - ts[0]
        C = lambda n: jax.vmap(task.cost)(simulate(sys, w, ts, task, nudge=n), ts).sum() * dt
        r = jax.grad(C)(jnp.zeros_like(xF)) / dt
        return xF - eta * jnp.roll(r, 1, axis=0)     # n_k acts on x_{k+1}
    return sup