"""Laplacian and biharmonic benchmarks for PINNs.

Compares JAX AD (forward/reverse nesting + vmap) against taylax
Taylor polynomial propagation for batched high-order differentiation
on a realistic PINN-scale MLP.

Architecture : d -> 256 -> 256 -> 256 -> 1 (tanh activations)
Batch size   : 1024 collocation points
Operators    : Laplacian (order 2), Biharmonic (order 4)

Methods for the Laplacian:
  1. jacfwd(jacrev) + vmap  -- full d x d Hessian, then trace
  2. HVP loop + vmap        -- d forward-over-reverse HVPs
  3. UnmixedTP (order 2)    -- 2d+1 monomials, single forward pass

Methods for the Biharmonic:
  4. jvp^3(grad) + vmap     -- 3 nested forward jvps of the gradient, per direction
  5. UnmixedTP (order 4)    -- 4d+1 monomials, single forward pass

Key insight: the Laplacian and biharmonic only involve unmixed derivatives
(d^k f / dx_i^k), so UnmixedTensorPolynomial is exact. It tracks O(d*K)
monomials vs O(d^K) for full tensors, and propagates in a single forward
pass vs K nested AD transforms.
"""

import time
from functools import partial
from math import comb

import jax
import jax.numpy as jnp
from jax import random

from taylax import UnmixedTensorPolynomial, pjet


# ---------------------------------------------------------------------------
# Neural network (PINN-scale MLP)
# ---------------------------------------------------------------------------


def init_mlp(key, d_in, hidden, d_out=1):
    """Initialize d_in -> hidden -> hidden -> hidden -> d_out."""
    keys = random.split(key, 4)
    scale = lambda k, m, n: random.normal(k, (m, n)) / jnp.sqrt(m)
    return {
        "W1": scale(keys[0], d_in, hidden), "b1": jnp.zeros(hidden),
        "W2": scale(keys[1], hidden, hidden), "b2": jnp.zeros(hidden),
        "W3": scale(keys[2], hidden, hidden), "b3": jnp.zeros(hidden),
        "W4": scale(keys[3], hidden, d_out), "b4": jnp.zeros(d_out),
    }


def mlp(params, x):
    """Forward pass: x -> tanh -> tanh -> tanh -> linear -> scalar."""
    h = jnp.tanh(x @ params["W1"] + params["b1"])
    h = jnp.tanh(h @ params["W2"] + params["b2"])
    h = jnp.tanh(h @ params["W3"] + params["b3"])
    y = h @ params["W4"] + params["b4"]
    return y.squeeze(-1)


# ---------------------------------------------------------------------------
# Laplacian methods (per-point; batched via vmap externally)
# ---------------------------------------------------------------------------


def laplacian_jacfwd_jacrev(f, x):
    """tr(H) where H = jacfwd(jacrev(f))(x)."""
    H = jax.jacfwd(jax.jacrev(f))(x)
    return jnp.trace(H)


def laplacian_hvp(f, x):
    """Sum_i e_i^T H e_i via d forward-over-reverse HVPs."""
    d = x.shape[0]
    g = jax.grad(f)

    def hvp_i(i):
        e_i = jnp.zeros_like(x).at[i].set(1.0)
        _, Hv = jax.jvp(g, (x,), (e_i,))
        return Hv[i]

    return sum(hvp_i(i) for i in range(d))


def laplacian_unmixed_tp(f, x):
    """Order-2 UnmixedTP through forward graph, read diagonal coefficients."""
    d = x.shape[0]
    p = UnmixedTensorPolynomial.identity(x, order=2)
    result = pjet(f, max_order=2)(p)
    return _extract_diagonal_deriv(result, d, order=2)


# ---------------------------------------------------------------------------
# Biharmonic methods (per-point)
# ---------------------------------------------------------------------------


def biharmonic_jvp_chain(f, x):
    """Sum_i d^4 f/dx_i^4 via jvp^3(grad(f)) -- 3 nested jvps per direction."""
    d = x.shape[0]
    g = jax.grad(f)

    def d4_i(i):
        e_i = jnp.zeros_like(x).at[i].set(1.0)

        def d2f_i(x):
            _, v = jax.jvp(g, (x,), (e_i,))
            return v[i]

        def d3f_i(x):
            _, v = jax.jvp(d2f_i, (x,), (e_i,))
            return v

        _, v = jax.jvp(d3f_i, (x,), (e_i,))
        return v

    return sum(d4_i(i) for i in range(d))


def biharmonic_unmixed_tp(f, x):
    """Order-4 UnmixedTP through forward graph, read 4th-order diagonal."""
    d = x.shape[0]
    p = UnmixedTensorPolynomial.identity(x, order=4)
    result = pjet(f, max_order=4)(p)
    return _extract_diagonal_deriv(result, d, order=4)


# ---------------------------------------------------------------------------
# Extraction helper
# ---------------------------------------------------------------------------


def _extract_diagonal_deriv(poly, d, order):
    """Extract Sum_i d^k f / dx_i^k from Taylor polynomial coefficients.

    The stored coefficient at (0,...,k,...,0) is f^(k)/k!, so
    the k-th derivative is k! * coefficient.

    For the canonical unmixed ordering, the order-k coefficient for
    variable i is at index order*(i+1). So coeffs[order::order] gives
    all d diagonal k-th derivatives, and we just sum them.
    """
    factorial = 1
    for k in range(1, order + 1):
        factorial *= k

    # In canonical unmixed ordering: index for (var i, degree k) = 1 + i*K + (k-1)
    # For degree = order: index = 1 + i*order + (order-1) = order*(i+1)
    # So coeffs[order::order] picks indices order, 2*order, ..., d*order
    return float(factorial) * jnp.sum(poly.coeffs[..., order::order])


# ---------------------------------------------------------------------------
# Benchmark harness
# ---------------------------------------------------------------------------


BATCH_SIZE = 1024


def benchmark(fn, n_warmup=3, n_runs=20):
    """JIT-compile, warm up, then time n_runs. Returns (result, median_ms, compile_ms)."""
    # First call includes compilation
    t0 = time.perf_counter()
    result = fn()
    jax.block_until_ready(result)
    compile_ms = (time.perf_counter() - t0) * 1000

    for _ in range(n_warmup - 1):
        result = fn()
        jax.block_until_ready(result)

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        result = fn()
        jax.block_until_ready(result)
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    median = sorted(times)[len(times) // 2]
    return result, median, compile_ms


def run_laplacian_benchmark(d, hidden=256, seed=42):
    """Batched Laplacian benchmark."""
    key = random.PRNGKey(seed)
    params = init_mlp(key, d, hidden)
    X = random.normal(random.PRNGKey(seed + 1), (BATCH_SIZE, d))
    f = partial(mlp, params)

    print(f"\n{'=' * 78}")
    print(f"  Laplacian:  d={d},  hidden={hidden},  batch={BATCH_SIZE}")
    print(f"{'=' * 78}")

    jit_fwd_rev = jax.jit(jax.vmap(lambda x: laplacian_jacfwd_jacrev(f, x)))
    jit_hvp = jax.jit(jax.vmap(lambda x: laplacian_hvp(f, x)))
    jit_unmixed = jax.jit(jax.vmap(lambda x: laplacian_unmixed_tp(f, x)))

    methods = [
        ("jacfwd(jacrev) + vmap", jit_fwd_rev),
        ("HVP loop + vmap", jit_hvp),
        ("UnmixedTP (order 2) + vmap", jit_unmixed),
    ]

    fmt = "  {name:35s}  val={val:+10.4f}   exec={exec:8.2f} ms   compile={comp:8.0f} ms"

    results = {}
    for name, compiled_fn in methods:
        try:
            vals, t_ms, c_ms = benchmark(lambda cf=compiled_fn: cf(X))
            ref_val = float(vals[0])
            results[name] = (ref_val, t_ms)
            print(fmt.format(name=name, val=ref_val, exec=t_ms, comp=c_ms))
        except Exception as e:
            print(f"  {name:35s}  FAILED: {e}")

    vals = [v for v, _ in results.values()]
    if len(vals) >= 2:
        ref = vals[0]
        max_diff = max(abs(v - ref) for v in vals[1:])
        print(f"\n  Max disagreement (sample 0): {max_diff:.2e}")


def run_biharmonic_benchmark(d, hidden=256, seed=42):
    """Batched Biharmonic benchmark."""
    key = random.PRNGKey(seed)
    params = init_mlp(key, d, hidden)
    X = random.normal(random.PRNGKey(seed + 1), (BATCH_SIZE, d))
    f = partial(mlp, params)

    print(f"\n{'=' * 78}")
    print(f"  Biharmonic:  d={d},  hidden={hidden},  batch={BATCH_SIZE}")
    print(f"{'=' * 78}")

    jit_jvp_chain = jax.jit(jax.vmap(lambda x: biharmonic_jvp_chain(f, x)))
    jit_unmixed = jax.jit(jax.vmap(lambda x: biharmonic_unmixed_tp(f, x)))

    methods = [
        ("jvp^3(grad) + vmap", jit_jvp_chain),
        ("UnmixedTP (order 4) + vmap", jit_unmixed),
    ]

    fmt = "  {name:35s}  val={val:+10.2f}   exec={exec:8.2f} ms   compile={comp:8.0f} ms"

    results = {}
    for name, compiled_fn in methods:
        try:
            vals, t_ms, c_ms = benchmark(lambda cf=compiled_fn: cf(X))
            ref_val = float(vals[0])
            results[name] = (ref_val, t_ms)
            print(fmt.format(name=name, val=ref_val, exec=t_ms, comp=c_ms))
        except Exception as e:
            print(f"  {name:35s}  FAILED: {e}")

    vals = [v for v, _ in results.values()]
    if len(vals) >= 2:
        ref = vals[0]
        max_diff = max(abs(v - ref) for v in vals[1:])
        print(f"\n  Max disagreement (sample 0): {max_diff:.2e}")


# ---------------------------------------------------------------------------
# Monomial count table
# ---------------------------------------------------------------------------


def monomial_count_table():
    """Print monomial counts for Full vs Unmixed at orders 2 and 4."""
    print(f"\n{'=' * 62}")
    print(f"  Monomial counts: Full C(d+K,K) vs Unmixed (dK+1)")
    print(f"{'=' * 62}")
    print(f"  {'d':>4s}  {'K':>3s}  {'Full':>14s}  {'Unmixed':>10s}  {'Ratio':>8s}")
    print(f"  {'─' * 4}  {'─' * 3}  {'─' * 14}  {'─' * 10}  {'─' * 8}")
    for K in [2, 4]:
        for d in [2, 5, 10, 20, 50, 100]:
            nf = comb(d + K, K)
            nu = d * K + 1
            print(f"  {d:4d}  {K:3d}  {nf:14,d}  {nu:10,d}  {nf / nu:8.1f}x")
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    monomial_count_table()

    print("\n" + "#" * 78)
    print("#  PART 1: Laplacian (order 2)")
    print("#" * 78)
    for d in [2, 5, 10, 20, 50, 100]:
        run_laplacian_benchmark(d)

    print("\n" + "#" * 78)
    print("#  PART 2: Biharmonic (order 4)")
    print("#" * 78)
    for d in [2, 5, 10, 20, 50, 100]:
        run_biharmonic_benchmark(d)
