# Laplacian Benchmark Results: Taylor Propagation vs JAX AD

## Setup

We compute the Laplacian of a 3-layer MLP (d_in -> 32 -> 32 -> 1, tanh activations) using seven methods, all JIT-compiled. The Laplacian only involves unmixed second derivatives: Delta f = sum_i d^2 f / dx_i^2.

## Results (median runtime in ms, CPU)

| d | fwd(rev) | fwd(fwd) | rev(rev) | HVP | FullTP | UnmixedTP | Taylor/rev |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.02 | 0.02 | 0.02 | 0.02 | 0.03 | 0.02 | 0.04 |
| 5 | 0.02 | 0.01 | 0.02 | 0.01 | 0.11 | 0.04 | 0.06 |
| 10 | 0.02 | 0.01 | 0.02 | 0.02 | 3.41 | 0.09 | 0.08 |
| 20 | 0.03 | 0.04 | 0.01 | 0.00 | 59.8 | 0.26 | 0.58 |
| 50 | 0.06 | 0.24 | 0.05 | 0.02 | -- | 0.97 | 3.19 |
| 100 | 0.07 | 0.44 | 0.09 | 0.02 | -- | 3.81 | 7.89 |

All methods agree to ~1e-7 (float32). FullTP skipped for d>20 (O(d^2) monomials make it impractical).

## Method descriptions

1. **jacfwd(jacrev)**: Materialize the full d x d Hessian via forward-over-reverse, then trace. Standard approach.
2. **jacfwd(jacfwd)**: Pure forward mode. Materializes d tangent vectors for the outer jacfwd, each carrying d tangent vectors for the inner jacfwd. O(d^2) tangent work.
3. **jacrev(jacrev)**: Pure reverse mode. Inner reverse gives gradient (R^d -> R^d), outer reverse differentiates that.
4. **HVP loop**: d Hessian-vector products with unit vectors e_i via jvp(grad(f)). Forward-over-reverse, one pass per diagonal entry.
5. **FullTensorPolynomial**: Propagate order-2 Taylor polynomial (all C(d+2,2) monomials) through the forward graph via pjet. Read off diagonal second-order coefficients. Exact but O(d^2) monomials.
6. **UnmixedTP (order 2)**: Propagate order-2 Taylor polynomial with only unmixed multiindices (2d+1 monomials) through the forward graph. Exact for the Laplacian because it only needs unmixed second derivatives, and for MLPs (linear + element-wise layers) the per-variable 1D decomposition captures these exactly.
7. **Taylor-over-reverse**: The Taylor analog of forward-over-reverse. Compute g = grad(f) via reverse mode, then propagate an order-1 UnmixedTP (d+1 monomials) through the gradient's Jaxpr. The diagonal of the resulting Jacobian polynomial gives d^2 f / dx_i^2.

## Key findings

### 1. UnmixedTP is exact for the Laplacian (not an approximation)

The initial implementation had a docstring claiming UnmixedTP was an approximation for dense networks. This was wrong. The Laplacian only involves unmixed second derivatives d^2 f / dx_i^2. For MLPs with dense linear layers + element-wise activations:

- Linear layers (matmul + bias) are handled by scalar_mul + add on the polynomial -- no mixed terms generated.
- Element-wise activations (tanh) use compose_univariate, which decomposes into d independent 1D Taylor recurrences. Each recurrence correctly computes the second derivative along one variable.

The per-variable 1D decomposition gives the exact unmixed second derivatives at each layer. We verified agreement to ~1e-7 with all AD methods up to d=100.

### 2. Hash overflow bug at d >= 17

The `to_canonical` and `compose_univariate` methods used hash-based multiindex matching:
```python
powers = base ** jnp.arange(d)  # base = max_order + 2 = 4 for order 2
```
For d >= 17, `4^16 > 2^31` overflows int32, causing hash collisions and wrong coefficient scatter. This was the source of disagreement at d=20, not float32 precision.

**Fix for UnmixedTP**: Replaced hash-based lookup with direct index computation. The canonical unmixed ordering is deterministic -- monomial (var=i, degree=k) maps to index `1 + offset_i + k - 1` -- so no hashing is needed at all.

**Fix for FullTP**: Replaced integer hash with Python dict keyed by multiindex tuples (arbitrary precision). Since multiindices are static (not JAX-traced), this runs at trace time with zero overflow risk.

### 3. JIT is essential for Taylor propagation

Without JIT, the pjet interpreter runs in Python at each call -- walking the Jaxpr primitive-by-primitive, dispatching handlers, creating intermediate TensorPolynomial objects. This made UnmixedTP appear 100-300x slower than AD methods.

With JIT, the interpreter runs once at trace time, producing a single XLA computation graph. All subsequent calls execute compiled code. This brought UnmixedTP from ~113ms to ~0.26ms at d=20.

### 4. XLA makes AD methods very hard to beat for low-order derivatives

Even after JIT, the AD methods (especially HVP loop and jacrev(jacrev)) are 10-100x faster than Taylor propagation for this benchmark. The reasons:

**Asymptotic cost is the same**: For this architecture, all methods are O(d^2 * hidden) due to the first layer's matmul W1 @ x mapping from d dimensions. The UnmixedTP turns this into a (hidden, d) x (d, 2d+1) matmul; the HVP loop does d separate (hidden, d) x (d, 1) matmuls. Same total FLOPS.

**XLA constant factors favor AD**: JAX's AD transforms (jacfwd, jacrev, jvp, vjp) produce computation graphs that XLA compiles into very tight code -- fused kernels, optimal memory layout, native vectorization of tangent/cotangent propagation. The Taylor polynomial approach produces a wider graph with more intermediate buffers (coefficient arrays at each layer), giving XLA less room to fuse.

**The scaling patterns match theory**:
- jacfwd(jacfwd) degrades as O(d^2) -- pure forward mode, visible at d=100 (0.44ms)
- jacrev(jacrev) stays cheap -- for f: R^d -> R, both reverse passes see small output dimensions
- HVP loop is near-constant -- XLA fuses the d forward-over-reverse passes aggressively
- UnmixedTP grows linearly in d (0.02 -> 3.8ms from d=2 to d=100) -- the 2d+1 coefficient columns dominate

### 5. Taylor-over-reverse is slower than order-2 forward

We implemented the Taylor analog of forward-over-reverse: propagate order-1 UnmixedTP (d+1 monomials) through the gradient Jaxpr instead of order-2 (2d+1 monomials) through the forward Jaxpr.

Despite fewer monomials (d+1 vs 2d+1), it's ~2x slower because the gradient Jaxpr is ~2-3x larger than the forward Jaxpr (each forward op generates VJP residuals + backward ops). The overhead of the larger graph outweighs the monomial savings.

## Where Taylor propagation should win

The benchmark uses a small network and order-2 derivatives, which is the sweet spot for JAX's AD. Taylor propagation should outperform AD in scenarios where:

1. **Higher-order derivatives (order 3+)**: AD requires nesting more transforms (e.g., jacfwd(jacfwd(jacrev)) for third derivatives), each multiplying the graph size. Taylor mode just adds more monomials -- O(d*K) for unmixed -- with a single forward pass.

2. **Custom primitives / non-standard operations**: pjet can propagate through any function expressible as a Jaxpr, even if the function uses custom primitives without registered AD rules, as long as the Taylor propagation rules are defined.

3. **Batched evaluation**: When computing Taylor expansions at many points simultaneously, the polynomial coefficient arrays naturally batch, potentially matching AD's parallelism.

4. **Need the full polynomial, not just one derivative**: If you need all unmixed derivatives up to order K (not just the Laplacian), Taylor propagation computes them all in one pass. AD would need O(d^K) nested derivative evaluations.
