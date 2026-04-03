"""Jacobian and higher-order tensor benchmarks for R^n -> R^n mappings.

Compares JAX AD against taylax Taylor polynomial propagation for:

PART 1 — R^n -> R^n Jacobian (order 1):
  1. jacfwd(f)(x)                — standard forward-mode Jacobian
  2. FullTP (order 1) + pjet     — propagate C(n+1,1)=n+1 monomials, single pass

PART 2 — Full p-th order derivative tensor for R^n -> R^n:
  3. nested jacfwd^p(f)(x)       — p nested forward-mode transforms
                                   output shape: (n,) + (n,)*p = (n,n,...,n)
  4. FullTP (order p) + pjet     — propagate C(n+p,p) monomials, single pass
                                   output: (n, C(n+p,p)) coefficient matrix

Key insight: jacfwd^p creates a graph whose size grows exponentially in p
(each nesting multiplies tangent vectors). FullTP propagates C(n+p,p)
monomials through one forward pass — polynomial in n for fixed p.

Architecture: n -> 128 -> 128 -> n (tanh activations)
"""

import time
from functools import partial
from math import comb, factorial

import jax
import jax.numpy as jnp
from jax import random

from taylax import FullTensorPolynomial, pjet


# ---------------------------------------------------------------------------
# Neural network (R^n -> R^n)
# ---------------------------------------------------------------------------


def init_mlp(key, n, hidden):
    """n -> hidden -> hidden -> n MLP."""
    keys = random.split(key, 4)
    scale = lambda k, m, o: random.normal(k, (m, o)) / jnp.sqrt(m)
    return {
        "W1": scale(keys[0], n, hidden), "b1": jnp.zeros(hidden),
        "W2": scale(keys[1], hidden, hidden), "b2": jnp.zeros(hidden),
        "W3": scale(keys[2], hidden, n), "b3": jnp.zeros(n),
    }


def mlp(params, x):
    """Forward pass: x -> tanh -> tanh -> linear."""
    h = jnp.tanh(x @ params["W1"] + params["b1"])
    h = jnp.tanh(h @ params["W2"] + params["b2"])
    return h @ params["W3"] + params["b3"]


# ---------------------------------------------------------------------------
# Benchmark harness
# ---------------------------------------------------------------------------


def benchmark(fn, n_warmup=3, n_runs=15):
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
        times.append((time.perf_counter() - t0) * 1000)

    median = sorted(times)[len(times) // 2]
    return result, median, compile_ms


# ---------------------------------------------------------------------------
# PART 1: R^n -> R^n Jacobian (order 1)
# ---------------------------------------------------------------------------


def jacobian_jacfwd(f, x):
    """Full Jacobian via jacfwd. Returns (n, n)."""
    return jax.jacfwd(f)(x)


def jacobian_full_tp(f, x):
    """Full Jacobian via FullTP order-1 propagation.

    coeffs shape: (n, n+1). Column 0 = f(center), columns 1..n are
    derivatives keyed by multiindex ordering (reverse lexicographic).
    We return the raw coefficients — correctness is verified via
    polynomial evaluation, not direct comparison of Jacobian entries.
    """
    p = FullTensorPolynomial.identity(x, order=1)
    result = pjet(f, max_order=1)(p)
    return result


def run_jacobian_benchmark(n, hidden=128, batch=256, seed=42):
    key = random.PRNGKey(seed)
    params = init_mlp(key, n, hidden)
    X = random.normal(random.PRNGKey(seed + 1), (batch, n))
    f = partial(mlp, params)

    n_mono = n + 1
    print(f"\n{'=' * 72}")
    print(f"  Jacobian R^{n} -> R^{n}:  hidden={hidden}, batch={batch}")
    print(f"  FullTP monomials: {n_mono}  (n+1)")
    print(f"{'=' * 72}")

    jit_ad = jax.jit(jax.vmap(lambda x: jacobian_jacfwd(f, x)))
    # For timing, return just the coeffs array (avoids pytree overhead in vmap)
    jit_tp = jax.jit(jax.vmap(lambda x: jacobian_full_tp(f, x).coeffs))

    fmt = "  {name:30s}  exec={exec:8.2f} ms   compile={comp:8.0f} ms"

    results = {}
    for name, compiled_fn in [
        ("jacfwd", jit_ad),
        ("FullTP (order 1)", jit_tp),
    ]:
        try:
            vals, t_ms, c_ms = benchmark(lambda cf=compiled_fn: cf(X))
            results[name] = (vals, t_ms)
            print(fmt.format(name=name, exec=t_ms, comp=c_ms))
        except Exception as e:
            print(f"  {name:30s}  FAILED: {e}")

    if len(results) == 2:
        # Verify via evaluation at a nearby point
        x0 = X[0]
        dx = 0.001 * jnp.ones(n)
        exact = f(x0 + dx)
        tp = jacobian_full_tp(f, x0)
        approx = tp.evaluate(x0 + dx)
        max_diff = float(jnp.max(jnp.abs(exact - approx)))
        ratio = results["FullTP (order 1)"][1] / results["jacfwd"][1]
        print(f"\n  Eval disagreement: {max_diff:.2e}")
        print(f"  TP / AD ratio:     {ratio:.2f}x")


# ---------------------------------------------------------------------------
# PART 2: Full p-th order derivative tensor (R^n -> R^n)
# ---------------------------------------------------------------------------


def nested_jacfwd(f, x, p):
    """p nested jacfwd transforms.

    For f: R^n -> R^n, returns shape (n,)*p + (n,) = (n, n, ..., n)
    with p+1 axes. E.g. p=2 gives (n, n, n).
    """
    g = f
    for _ in range(p):
        g = jax.jacfwd(g)
    return g(x)


def full_tp_order_p(f, x, p):
    """FullTP propagation at order p.

    Returns coeffs of shape (n, C(n+p,p)) encoding all derivatives
    up to order p of f: R^n -> R^n.
    """
    poly = FullTensorPolynomial.identity(x, order=p)
    result = pjet(f, max_order=p)(poly)
    return result.coeffs


def run_tensor_benchmark(n, p, hidden=128, seed=42):
    """Full p-th order derivative tensor for f: R^n -> R^n."""
    # Reduce batch for expensive cases
    batch = max(16, 256 // (n ** (p - 1)))
    batch = min(batch, 256)

    key = random.PRNGKey(seed)
    params = init_mlp(key, n, hidden)
    X = random.normal(random.PRNGKey(seed + 1), (batch, n))
    f = partial(mlp, params)

    n_mono = comb(n + p, p)
    ad_tensor_elems = n ** (p + 1)  # output shape (n,)*(p+1)

    print(f"\n{'=' * 72}")
    print(f"  Order-{p} tensor:  f: R^{n} -> R^{n},  hidden={hidden}, batch={batch}")
    print(f"  FullTP: {n} x {n_mono:,} coeffs = {n * n_mono:,} values")
    print(f"  AD tensor: {n}^{p+1} = {ad_tensor_elems:,} elements")
    print(f"{'=' * 72}")

    # AD: p nested jacfwd
    def ad_fn(x):
        return nested_jacfwd(f, x, p)

    # FullTP: single forward pass
    def tp_fn(x):
        return full_tp_order_p(f, x, p)

    jit_ad = jax.jit(jax.vmap(ad_fn))
    jit_tp = jax.jit(jax.vmap(tp_fn))

    fmt = "  {name:30s}  exec={exec:8.2f} ms   compile={comp:8.0f} ms"

    results = {}
    for name, compiled_fn in [
        (f"jacfwd^{p}", jit_ad),
        (f"FullTP (order {p})", jit_tp),
    ]:
        try:
            vals, t_ms, c_ms = benchmark(lambda cf=compiled_fn: cf(X))
            results[name] = (vals, t_ms)
            print(fmt.format(name=name, exec=t_ms, comp=c_ms))
        except Exception as e:
            print(f"  {name:30s}  FAILED: {e}")

    if len(results) == 2:
        ratio = results[f"FullTP (order {p})"][1] / results[f"jacfwd^{p}"][1]
        print(f"\n  TP / AD ratio: {ratio:.2f}x")

        # Verify via polynomial evaluation at a nearby point
        x0 = X[0]
        dx = 0.001 * jnp.ones(n)
        exact = f(x0 + dx)
        tp_poly = FullTensorPolynomial.identity(x0, order=p)
        tp_result = pjet(f, max_order=p)(tp_poly)
        approx = tp_result.evaluate(x0 + dx)
        max_diff = float(jnp.max(jnp.abs(exact - approx)))
        print(f"  Eval disagreement: {max_diff:.2e}")


# ---------------------------------------------------------------------------
# Monomial count comparison
# ---------------------------------------------------------------------------


def monomial_table():
    """Show how FullTP monomial count compares to AD's tensor size."""
    print(f"\n{'=' * 72}")
    print(f"  FullTP coefficients  vs  AD tensor elements  (f: R^n -> R^n)")
    print(f"{'=' * 72}")
    print(f"  {'n':>4s}  {'p':>3s}  {'n*C(n+p,p)':>14s}  {'n^(p+1)':>14s}  {'AD/TP':>8s}")
    print(f"  {'─' * 4}  {'─' * 3}  {'─' * 14}  {'─' * 14}  {'─' * 8}")
    for p in [1, 2, 3, 4]:
        for n in [2, 5, 10, 20]:
            tp_vals = n * comb(n + p, p)
            ad_vals = n ** (p + 1)
            print(f"  {n:4d}  {p:3d}  {tp_vals:14,d}  {ad_vals:14,d}  {ad_vals / tp_vals:8.1f}x")
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    monomial_table()

    print("\n" + "#" * 72)
    print("#  PART 1: R^n -> R^n Jacobian (order 1)")
    print("#" * 72)
    for n in [2, 5, 10, 20, 50]:
        run_jacobian_benchmark(n)

    print("\n" + "#" * 72)
    print("#  PART 2: Full p-th order derivative tensor (R^n -> R^n)")
    print("#" * 72)

    print("\n--- Order 2 (Hessian of each output component) ---")
    for n in [2, 5, 10, 20]:
        run_tensor_benchmark(n, p=2)

    print("\n--- Order 3 ---")
    for n in [2, 5, 10]:
        run_tensor_benchmark(n, p=3)

    print("\n--- Order 4 ---")
    for n in [2, 5, 10]:
        run_tensor_benchmark(n, p=4)
