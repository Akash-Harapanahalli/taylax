"""UnmixedTensorPolynomial — concrete subclass tracking only unmixed multiindices.

Tracks only multiindices where at most one component is nonzero:
(0,...,0), (k,0,...,0), (0,k,...,0), etc. For d variables and order K,
the canonical set has d*K + 1 monomials (linear in d, not exponential).

compose_univariate decomposes into d independent 1D compositions, giving
O(d*K) cost instead of O(K*m^2) for the full Horner scheme.
"""

import math
from functools import lru_cache

import jax.numpy as jnp
from jax import lax
from jax.tree_util import register_pytree_node_class
from jaxtyping import Array, ArrayLike
import numpy as onp

from taylax.multiindex import MultiIndex, MultiIndexArray
from taylax.pytree_utils import (
    PyTreeShape,
    pack_pytree,
    leaf_slice,
    max_leaf_order,
    normalize_leaf_order,
)
from taylax.tensor_polynomial import TensorPolynomial
from taylax.univariate import get_univariate_rule


# ---------------------------------------------------------------------------
# Canonical unmixed multiindex generation
# ---------------------------------------------------------------------------


@lru_cache(maxsize=128)
def unmixed_exponents(d: int, max_order: int) -> MultiIndexArray:
    """Generate canonical unmixed multiindices for d variables up to max_order.

    Returns the constant (0,...,0) followed by (k, 0,...,0) for k=1..K,
    then (0, k, 0,...,0) for k=1..K, etc.

    Total count: d * max_order + 1.
    """
    exps = [(0,) * d]
    for i in range(d):
        for k in range(1, max_order + 1):
            e = [0] * d
            e[i] = k
            exps.append(tuple(e))
    return MultiIndexArray(MultiIndex(*e) for e in exps)


@lru_cache(maxsize=128)
def unmixed_leaf_exponents(
    leaf_shapes: "tuple[tuple[int, ...], ...]",
    leaf_order: "tuple[int, ...]",
) -> MultiIndexArray:
    """Generate unmixed multiindices with per-leaf degree bounds.

    For each scalar variable in each leaf, generates univariate
    monomials up to that leaf's order bound.
    """
    d = sum(math.prod(s) if s else 1 for s in leaf_shapes)
    exps = [(0,) * d]
    offset = 0
    for leaf_idx, (shape, order) in enumerate(zip(leaf_shapes, leaf_order)):
        size = math.prod(shape) if shape else 1
        for var in range(size):
            for k in range(1, order + 1):
                e = [0] * d
                e[offset + var] = k
                exps.append(tuple(e))
        offset += size
    return MultiIndexArray(MultiIndex(*e) for e in exps)


def _is_unmixed(mi: MultiIndex) -> bool:
    """Check if a multiindex is unmixed (at most one nonzero component)."""
    nonzero = sum(1 for a in mi if a != 0)
    return nonzero <= 1




def _unmixed_canonical_index(flat_var, degree, leaf_shapes, leaf_order):
    """Map (flat_var, degree) to canonical unmixed monomial index.

    Returns -1 if the degree exceeds the leaf's order bound.
    """
    if degree == 0:
        return 0
    offset = 0
    canonical_offset = 1
    for shape, lo in zip(leaf_shapes, leaf_order):
        size = math.prod(shape) if shape else 1
        if offset <= flat_var < offset + size:
            if degree > lo:
                return -1
            v = flat_var - offset
            return canonical_offset + v * lo + (degree - 1)
        canonical_offset += size * lo
        offset += size
    return -1


# ---------------------------------------------------------------------------
# Pure coefficient composition (no TensorPolynomial objects)
# ---------------------------------------------------------------------------


def unmixed_compose_coeffs(coeffs, func, d, K, leaf_shapes, leaf_order):
    """Compose univariate function with unmixed polynomial coefficients.

    Uses the O(K²) recurrence rules from univariate.py directly,
    vmapped over the d spatial dimensions. Each variable's coefficients
    form an independent 1D Taylor series [c, b1, ..., bK], and the
    registered recurrence is applied to each independently.

    Cost: O(d·K²) — no Horner loop, no polynomial multiplication.

    Parameters
    ----------
    coeffs : Array, shape (*output_shape, m)
        Input polynomial coefficients in canonical unmixed order.
    func : callable
        Scalar univariate function (must be registered in univariate.py).
    d : int
        Number of input variables.
    K : int
        Maximum polynomial order.
    leaf_shapes : tuple of tuples
        Shapes of input pytree leaves.
    leaf_order : tuple of ints
        Per-leaf order bounds.

    Returns
    -------
    Array, shape (*output_shape, m)
        Composed polynomial coefficients.
    """
    m = coeffs.shape[-1]
    output_shape = coeffs.shape[:-1]
    n_flat = math.prod(output_shape) if output_shape else 1
    coeffs_flat = coeffs.reshape(n_flat, m)
    c_flat = coeffs_flat[:, 0]  # constant term, shape (n_flat,)

    # 1. Get the O(K²) recurrence rule
    rule = get_univariate_rule(func)
    if rule is None:
        raise ValueError(f"No Taylor recurrence registered for {func}")

    # 2. Extract per-variable shifted coefficients: (n_flat, d, K)
    uniform_order = len(set(leaf_order)) == 1 and K == leaf_order[0]
    if uniform_order and m == 1 + d * K:
        var_coeffs = coeffs_flat[:, 1:].reshape(n_flat, d, K)
    else:
        idx_map = onp.zeros((d, K), dtype=onp.intp)
        for i in range(d):
            for k_deg in range(1, K + 1):
                idx = _unmixed_canonical_index(i, k_deg, leaf_shapes, leaf_order)
                idx_map[i, k_deg - 1] = idx if idx >= 0 else 0
        var_coeffs = coeffs_flat[:, idx_map.reshape(-1)].reshape(n_flat, d, K)

    # 3. Build d independent 1D series: [c, b1, ..., bK]
    #    Fold d into the batch dimension so the rule handles it natively
    #    via its `...` indexing — no vmap overhead.
    c_broadcast = jnp.broadcast_to(c_flat[:, None, None], (n_flat, d, 1))
    indep_1d_series = jnp.concatenate([c_broadcast, var_coeffs], axis=-1)
    # (n_flat, d, K+1) → (n_flat * d, K+1)
    series_flat = indep_1d_series.reshape(n_flat * d, K + 1)

    # 4. Apply rule to all n_flat*d series at once
    composed_flat = rule(series_flat)  # (n_flat * d, K+1)
    composed = composed_flat.reshape(n_flat, d, K + 1)

    # 5. g(c) is identical across all d branches; take from the first
    g_c = composed[:, 0, 0:1]  # (n_flat, 1)
    per_var_out = composed[:, :, 1:]  # (n_flat, d, K)

    # 6. Assemble output
    if uniform_order and m == 1 + d * K:
        out_coeffs = jnp.concatenate(
            [g_c, per_var_out.reshape(n_flat, d * K)], axis=-1
        )
    else:
        canonical_mia = unmixed_leaf_exponents(leaf_shapes, leaf_order=tuple(leaf_order))
        num_out = canonical_mia.num_monomials
        out_coeffs = jnp.zeros((n_flat, num_out), dtype=coeffs.dtype)
        out_coeffs = out_coeffs.at[:, 0].set(g_c[:, 0])
        out_indices = idx_map.reshape(-1)
        values = per_var_out.reshape(n_flat, -1)
        out_coeffs = out_coeffs.at[:, out_indices].set(values)

    if output_shape:
        out_coeffs = out_coeffs.reshape(*output_shape, out_coeffs.shape[-1])
    else:
        out_coeffs = out_coeffs[0]

    return out_coeffs


# ---------------------------------------------------------------------------
# Sparse unmixed multiplication — O(d*K²) instead of O(d²*K²)
# ---------------------------------------------------------------------------


def unmixed_mul_coeffs(x, y, d, K):
    """Multiply two unmixed polynomial coefficient arrays sparsely.

    An unmixed polynomial is p(x) = p₀ + Σᵢ pᵢ(xᵢ). The product
    (keeping only unmixed terms) decomposes into d independent 1D
    Cauchy products:

        (p·q)₀ = p₀·q₀
        (p·q)ᵢ(xᵢ) = p₀·qᵢ(xᵢ) + q₀·pᵢ(xᵢ) + pᵢ(xᵢ)·qᵢ(xᵢ)

    where the 1D products are truncated at degree K.

    Cost: O(d·K²) vs O(d²·K²) for the dense outer-product approach.

    Parameters
    ----------
    x, y : Array, shape (..., 1 + d*K)
        Coefficient arrays in canonical unmixed order:
        [const, var0_deg1, ..., var0_degK, var1_deg1, ..., var{d-1}_degK]
    d : int
        Number of input variables.
    K : int
        Maximum polynomial order.

    Returns
    -------
    Array, shape (..., 1 + d*K)
    """
    m = 1 + d * K
    bc_shape = jnp.broadcast_shapes(x.shape[:-1], y.shape[:-1])
    x = jnp.broadcast_to(x, (*bc_shape, m))
    y = jnp.broadcast_to(y, (*bc_shape, m))

    p0 = x[..., 0]
    q0 = y[..., 0]

    # Extract per-variable branches: (..., d, K)
    p_br = x[..., 1:].reshape(*bc_shape, d, K)
    q_br = y[..., 1:].reshape(*bc_shape, d, K)

    # Cross-scalar terms: p0*q_branches + q0*p_branches
    new_br = p0[..., None, None] * q_br + q0[..., None, None] * p_br

    # 1D Cauchy products per variable, truncated at degree K.
    # Branch index j (degree j+1): cauchy_j = Σ_{k=0}^{j-1} p_br[k] * q_br[j-1-k]
    # Python loops unroll at JAX trace time → clean XLA graph.
    cauchy = [jnp.zeros((*bc_shape, d), dtype=x.dtype)]  # degree 1: no self-product
    for j in range(1, K):
        s = p_br[..., :, 0] * q_br[..., :, j - 1]
        for k in range(1, j):
            s = s + p_br[..., :, k] * q_br[..., :, j - 1 - k]
        cauchy.append(s)
    new_br = new_br + jnp.stack(cauchy, axis=-1)

    # New constant + flattened branches
    return jnp.concatenate(
        [(p0 * q0)[..., None], new_br.reshape(*bc_shape, d * K)], axis=-1
    )


# ---------------------------------------------------------------------------
# UnmixedTensorPolynomial
# ---------------------------------------------------------------------------


@register_pytree_node_class
class UnmixedTensorPolynomial(TensorPolynomial):
    """TensorPolynomial tracking only unmixed multiindices.

    An unmixed multiindex has at most one nonzero component, e.g.,
    (0,0,0), (3,0,0), (0,2,0). For d variables and max order K,
    the canonical set has d*K + 1 monomials.

    This is much cheaper than FullTensorPolynomial for large d or K,
    at the cost of discarding all mixed partial derivative information.
    """

    # ------------------------------------------------------------------
    # Canonical multiindex set
    # ------------------------------------------------------------------

    @classmethod
    def _canonical_multiindices(cls, leaf_shapes, leaf_order):
        return unmixed_leaf_exponents(leaf_shapes, leaf_order)

    # ------------------------------------------------------------------
    # Faa-di-Bruno: polynomial multiplication (unmixed projection)
    # ------------------------------------------------------------------

    def mul(self, other, max_order=None):
        """Multiply two polynomials, keeping only unmixed terms.

        Uses sparse O(d·K²) multiplication: decomposes into d independent
        1D Cauchy products instead of a dense O(d²·K²) outer product.
        """
        if not isinstance(other, TensorPolynomial):
            return self.scalar_mul(other)

        if self.d != other.d:
            raise ValueError(f"Domain dimensions must match: {self.d} vs {other.d}")

        d = self.d
        leaf_order = max_leaf_order(self.leaf_order, other.leaf_order)
        K = max(leaf_order)

        # Fast path: uniform-order canonical layout
        uniform = len(set(leaf_order)) == 1
        m = 1 + d * K
        if uniform and self.num_monomials == m and other.num_monomials == m:
            new_coeffs = unmixed_mul_coeffs(self.coeffs, other.coeffs, d, K)
            return UnmixedTensorPolynomial(
                new_coeffs,
                self.multiindices,
                self.flat_center,
                input_pytree=self.input_pytree,
                output_pytree=PyTreeShape.flat(new_coeffs.shape[:-1]),
                leaf_order=leaf_order,
            )

        # General fallback: dense outer product + scatter
        broadcast_shape = jnp.broadcast_shapes(
            self._output_shape, other._output_shape
        )
        m1 = self.num_monomials
        m2 = other.num_monomials

        exp1 = self.multiindices.to_numpy()[:, :, None]
        exp2 = other.multiindices.to_numpy()[:, None, :]
        product_exp = (exp1 + exp2).reshape(d, m1 * m2)
        product_mia = MultiIndexArray(product_exp)

        x_coeffs = jnp.broadcast_to(self.coeffs, (*broadcast_shape, m1))
        y_coeffs = jnp.broadcast_to(other.coeffs, (*broadcast_shape, m2))
        all_coeffs = (x_coeffs[..., :, None] * y_coeffs[..., None, :]).reshape(
            *broadcast_shape, m1 * m2
        )

        result = UnmixedTensorPolynomial(
            all_coeffs,
            product_mia,
            self.flat_center,
            input_pytree=self.input_pytree,
            output_pytree=PyTreeShape.flat(broadcast_shape),
            leaf_order=leaf_order,
        )
        return result.to_canonical(leaf_order)

    # ------------------------------------------------------------------
    # Canonicalization
    # ------------------------------------------------------------------

    def to_canonical(self, target_order=None):
        """Scatter coefficients into the canonical unmixed multiindex set.

        Only unmixed product terms survive; all mixed terms are dropped.
        Uses hash-based matching identical to FullTensorPolynomial but
        with the unmixed canonical set.
        """
        leaf_shapes = self._leaf_shapes
        num_leaves = len(leaf_shapes)

        if target_order is not None:
            if isinstance(target_order, int):
                leaf_order = tuple([target_order] * num_leaves)
            elif len(target_order) == num_leaves:
                leaf_order = tuple(target_order)
            else:
                leaf_order = self.leaf_order
        else:
            leaf_order = self.leaf_order

        leaf_order = tuple(leaf_order)

        canonical_mia = unmixed_leaf_exponents(leaf_shapes, leaf_order)
        num_canonical = canonical_mia.num_monomials

        # Direct index mapping: for each source multiindex, compute its
        # canonical target index (or -1 if mixed / out of bounds).
        d = self.d
        source_to_target = onp.full(self.num_monomials, -1, dtype=onp.intp)
        for src_idx, mi in enumerate(self.multiindices):
            if not _is_unmixed(mi):
                continue
            nonzero_var = -1
            degree = 0
            for j in range(d):
                val = int(mi[j])
                if val > 0:
                    nonzero_var = j
                    degree = val
                    break
            if nonzero_var == -1:
                source_to_target[src_idx] = 0  # constant
            else:
                idx = _unmixed_canonical_index(
                    nonzero_var, degree, leaf_shapes, leaf_order
                )
                source_to_target[src_idx] = idx

        valid = source_to_target >= 0
        canonical_indices = onp.where(valid, source_to_target, 0)
        masked_coeffs = jnp.where(jnp.array(valid), self.coeffs, 0.0)
        new_coeffs = jnp.zeros((*self.coeffs.shape[:-1], num_canonical), dtype=self.dtype)
        new_coeffs = new_coeffs.at[..., jnp.asarray(canonical_indices)].add(masked_coeffs)

        return UnmixedTensorPolynomial(
            new_coeffs,
            canonical_mia,
            self.flat_center,
            input_pytree=PyTreeShape(self._domain_treedef, leaf_shapes),
            output_pytree=self.output_pytree,
            leaf_order=leaf_order,
        )

    # ------------------------------------------------------------------
    # Faa-di-Bruno: univariate composition via per-variable 1D series
    # ------------------------------------------------------------------

    def compose_univariate(self, func, max_order=None):
        r"""Compute g(p(x)) decomposed into d independent 1D compositions.

        Delegates to :func:`unmixed_compose_coeffs` for the raw coefficient
        computation and wraps the result in a new UnmixedTensorPolynomial.
        """
        per_var_order = max_order if max_order is not None else self.max_order
        K = max(per_var_order) if isinstance(per_var_order, tuple) else per_var_order

        new_coeffs = unmixed_compose_coeffs(
            self.coeffs, func, self.d, K,
            self._leaf_shapes, self.leaf_order,
        )

        canonical_mia = unmixed_leaf_exponents(
            self._leaf_shapes, leaf_order=self.leaf_order
        )
        return UnmixedTensorPolynomial(
            new_coeffs,
            canonical_mia,
            self.flat_center,
            input_pytree=self.input_pytree,
            output_pytree=self.output_pytree,
            leaf_order=self.leaf_order,
        )


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------


def unmixed_tensor_polynomial(
    coeffs: ArrayLike,
    multiindices: "MultiIndexArray | ArrayLike",
    center: "ArrayLike",
) -> UnmixedTensorPolynomial:
    """Create an UnmixedTensorPolynomial from coefficients, multiindices, and center.

    Parameters
    ----------
    coeffs : ArrayLike
        Polynomial coefficients, shape ``(*output_shape, num_monomials)``.
    multiindices : MultiIndexArray or ArrayLike
        Monomial exponent table (should be unmixed).
    center : ArrayLike or PyTree[ArrayLike]
        Expansion point.

    Returns
    -------
    UnmixedTensorPolynomial
    """
    coeffs = jnp.asarray(coeffs)

    if not isinstance(multiindices, MultiIndexArray):
        multiindices = MultiIndexArray(multiindices)

    treedef, leaf_shapes, flat_center = pack_pytree(center)
    flat_center = jnp.asarray(flat_center)
    d = flat_center.shape[0]

    if multiindices.d != d:
        raise ValueError(
            f"Domain dimension mismatch: center has d={d} variables but "
            f"multiindices.d={multiindices.d}."
        )

    num_monomials = multiindices.num_monomials
    if coeffs.shape[-1] != num_monomials:
        raise ValueError(
            f"coeffs.shape[-1]={coeffs.shape[-1]} does not match "
            f"num_monomials={num_monomials}."
        )

    leaf_order_list = []
    for leaf_idx in range(len(leaf_shapes)):
        slc = leaf_slice(leaf_shapes, leaf_idx)
        max_deg = 0
        for mi in multiindices:
            deg = sum(int(mi[j]) for j in range(slc.start, slc.stop))
            if deg > max_deg:
                max_deg = deg
        leaf_order_list.append(max_deg)
    leaf_order = tuple(leaf_order_list)

    input_pytree = PyTreeShape(treedef, leaf_shapes)
    output_pytree = PyTreeShape.flat(coeffs.shape[:-1])

    return UnmixedTensorPolynomial(
        coeffs,
        multiindices,
        flat_center,
        input_pytree=input_pytree,
        output_pytree=output_pytree,
        leaf_order=leaf_order,
    )
