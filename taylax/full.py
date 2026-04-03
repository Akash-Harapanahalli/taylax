"""FullTensorPolynomial — concrete subclass tracking all multiindices.

Implements the full Faa-di-Bruno formula: mul computes the outer product
of all multiindices, compose_univariate uses the Horner scheme with full
multivariate multiplication. This is the most expensive but most general
polynomial representation.
"""

import math

import jax
import jax.numpy as jnp
from jax import lax
from jax.tree_util import register_pytree_node_class
from jaxtyping import Array, ArrayLike
import numpy as onp

from taylax._coeff_ops import (
    mul_coeffs,
    precompute_mul_scatter,
    precompute_sparse_mul,
    scatter_to_canonical,
    sparse_mul_coeffs,
)
from taylax.multiindex import MultiIndex, MultiIndexArray
from taylax.pytree_utils import (
    PyTreeShape,
    pack_pytree,
    leaf_slice,
    leaf_total_degree_exponents,
    check_leaf_bounds,
    max_leaf_order,
    normalize_leaf_order,
)
from taylax.tensor_polynomial import TensorPolynomial
from taylax.univariate import taylor_coefficients, get_univariate_rule, reciprocal_taylor


# ---------------------------------------------------------------------------
# Pure coefficient composition (no TensorPolynomial objects)
# ---------------------------------------------------------------------------


def full_compose_coeffs(coeffs, func, K, sparse_left_idx, sparse_right_idx,
                        sparse_target_idx, num_monomials):
    """Horner composition for full TP using raw coefficient arrays.

    Computes g(p(x)) where g is a scalar function and p is represented
    by its coefficient array. Uses lax.scan with raw array carry
    instead of TensorPolynomial objects.

    Parameters
    ----------
    coeffs : Array, shape (*output_shape, m)
        Input polynomial coefficients.
    func : callable
        Scalar univariate function (must be registered in univariate.py).
    K : int
        Maximum polynomial order.
    sparse_left_idx : array-like, shape (num_valid,)
        Left operand indices for valid product pairs.
    sparse_right_idx : array-like, shape (num_valid,)
        Right operand indices for valid product pairs.
    sparse_target_idx : array-like, shape (num_valid,)
        Target canonical indices for valid product pairs.
    num_monomials : int
        Number of monomials (= m = coeffs.shape[-1]).

    Returns
    -------
    Array, shape (*output_shape, m)
        Composed polynomial coefficients.
    """
    m = num_monomials
    output_shape = coeffs.shape[:-1]
    n_flat = math.prod(output_shape) if output_shape else 1
    c_flat = coeffs.reshape(n_flat, m)[:, 0]  # constant term

    # Taylor coefficients (batched natively, no vmap needed)
    g_raw = taylor_coefficients(func, c_flat, K)  # (n_flat, K+1)

    if output_shape:
        g_shaped = g_raw.reshape(*output_shape, K + 1)
    else:
        g_shaped = g_raw[0]  # (K+1,)

    # z = self - c (zero out constant term)
    z = coeffs.at[..., 0].set(0.0)

    # Horner init: carry = a_K as constant polynomial
    carry = jnp.zeros_like(coeffs)
    if output_shape:
        carry = carry.at[..., 0].set(g_shaped[..., K])
    else:
        carry = carry.at[0].set(g_shaped[K])

    def horner_step(carry_coeffs, a_k):
        new_carry = sparse_mul_coeffs(
            carry_coeffs, z,
            sparse_left_idx, sparse_right_idx, sparse_target_idx, m,
        )
        new_carry = new_carry.at[..., 0].add(a_k)
        return new_carry, None

    if output_shape:
        scan_as = jnp.moveaxis(g_shaped[..., :K], -1, 0)[::-1]
    else:
        scan_as = g_shaped[:K][::-1]

    result, _ = lax.scan(horner_step, carry, scan_as, unroll=K)
    return result


# ---------------------------------------------------------------------------
# FullTensorPolynomial
# ---------------------------------------------------------------------------


@register_pytree_node_class
class FullTensorPolynomial(TensorPolynomial):
    """TensorPolynomial tracking all multiindices up to the given order.

    The canonical multiindex set contains every α with per-leaf total
    degree bounded by leaf_order. This is the densest representation
    and uses the full Faa-di-Bruno formula for composition.
    """

    # ------------------------------------------------------------------
    # Faa-di-Bruno: polynomial multiplication
    # ------------------------------------------------------------------

    def mul(self, other, max_order=None):
        """Multiply two polynomials using sparse Cauchy product when possible.

        Uses precomputed sparse index triples for canonical × canonical
        multiplication, falling back to dense outer product for mixed cases.
        """
        if not isinstance(other, TensorPolynomial):
            return self.scalar_mul(other)

        if self.d != other.d:
            raise ValueError(f"Domain dimensions must match: {self.d} vs {other.d}")

        leaf_order = max_leaf_order(self.leaf_order, other.leaf_order)

        # Sparse path: both operands share the same canonical multiindices
        if (self.num_monomials == other.num_monomials
                and onp.array_equal(self.multiindices.to_numpy(),
                                    other.multiindices.to_numpy())):
            broadcast_shape = jnp.broadcast_shapes(
                self._output_shape, other._output_shape,
            )
            sparse_left, sparse_right, sparse_target = precompute_sparse_mul(
                self.multiindices,
            )
            new_coeffs = sparse_mul_coeffs(
                jnp.broadcast_to(self.coeffs, (*broadcast_shape, self.num_monomials)),
                jnp.broadcast_to(other.coeffs, (*broadcast_shape, self.num_monomials)),
                sparse_left, sparse_right, sparse_target, self.num_monomials,
            )
            return FullTensorPolynomial(
                new_coeffs,
                self.multiindices,
                self.flat_center,
                input_pytree=self.input_pytree,
                output_pytree=PyTreeShape.flat(broadcast_shape),
                leaf_order=leaf_order,
            )

        # Dense fallback for mixed multiindex sets
        broadcast_shape = jnp.broadcast_shapes(self._output_shape, other._output_shape)
        d = self.d
        m1 = self.num_monomials
        m2 = other.num_monomials

        exp1 = self.multiindices.to_numpy()[:, :, None]
        exp2 = other.multiindices.to_numpy()[:, None, :]
        all_mia = MultiIndexArray((exp1 + exp2).reshape(d, m1 * m2))

        x_coeffs = jnp.broadcast_to(self.coeffs, (*broadcast_shape, m1))
        y_coeffs = jnp.broadcast_to(other.coeffs, (*broadcast_shape, m2))

        coeff1 = x_coeffs[..., :, None]
        coeff2 = y_coeffs[..., None, :]
        all_coeffs = (coeff1 * coeff2).reshape(*broadcast_shape, m1 * m2)

        keep_mask = check_leaf_bounds(all_mia, self._leaf_shapes, leaf_order)
        kept_coeffs = jnp.where(keep_mask, all_coeffs, 0.0)

        result = FullTensorPolynomial(
            kept_coeffs,
            all_mia,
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
        """Convert to canonical (full) exponent structure.

        Scatters coefficients into the canonical multiindex set for
        the given order using hash-based matching.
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

        canonical_mia = leaf_total_degree_exponents(leaf_shapes, leaf_order)
        num_canonical = canonical_mia.num_monomials

        # Build dict: canonical multiindex tuple → canonical position
        canonical_map = {}
        for idx, mi in enumerate(canonical_mia):
            canonical_map[tuple(int(mi[j]) for j in range(self.d))] = idx

        # Map each source multiindex to its canonical position (-1 if absent)
        has_match = check_leaf_bounds(self.multiindices, leaf_shapes, leaf_order)
        source_to_target = onp.zeros(self.num_monomials, dtype=onp.intp)
        valid = onp.zeros(self.num_monomials, dtype=onp.bool_)
        for src_idx, mi in enumerate(self.multiindices):
            key = tuple(int(mi[j]) for j in range(self.d))
            if key in canonical_map:
                source_to_target[src_idx] = canonical_map[key]
                valid[src_idx] = True

        canonical_indices = onp.where(valid, source_to_target, 0)
        new_coeffs = scatter_to_canonical(
            self.coeffs, canonical_indices, valid, num_canonical
        )

        return FullTensorPolynomial(
            new_coeffs,
            canonical_mia,
            self.flat_center,
            input_pytree=PyTreeShape(self._domain_treedef, leaf_shapes),
            output_pytree=self.output_pytree,
            leaf_order=leaf_order,
        )

    # ------------------------------------------------------------------
    # Faa-di-Bruno: univariate composition via Horner
    # ------------------------------------------------------------------

    def compose_univariate(self, func, max_order=None):
        """Compute g(p(x)) using Horner's method with full multiplication.

        Delegates to :func:`full_compose_coeffs` for the raw coefficient
        computation using precomputed sparse mul indices.
        """
        per_var_order = max_order if max_order is not None else self.max_order
        K = max(per_var_order) if isinstance(per_var_order, tuple) else per_var_order

        sparse_left, sparse_right, sparse_target = precompute_sparse_mul(self.multiindices)
        new_coeffs = full_compose_coeffs(
            self.coeffs, func, K,
            sparse_left, sparse_right, sparse_target, self.num_monomials,
        )

        return FullTensorPolynomial(
            new_coeffs,
            self.multiindices,
            self.flat_center,
            input_pytree=self.input_pytree,
            output_pytree=self.output_pytree,
            leaf_order=self.leaf_order,
        )


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------


def full_tensor_polynomial(
    coeffs: ArrayLike,
    multiindices: "MultiIndexArray | ArrayLike",
    center: "ArrayLike",
) -> FullTensorPolynomial:
    """Create a FullTensorPolynomial from coefficients, multiindices, and center.

    Infers domain pytree structure from center and derives leaf_order.

    Parameters
    ----------
    coeffs : ArrayLike
        Polynomial coefficients, shape ``(*output_shape, num_monomials)``.
    multiindices : MultiIndexArray or ArrayLike
        Monomial exponent table.
    center : ArrayLike or PyTree[ArrayLike]
        Expansion point.

    Returns
    -------
    FullTensorPolynomial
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

    return FullTensorPolynomial(
        coeffs,
        multiindices,
        flat_center,
        input_pytree=input_pytree,
        output_pytree=output_pytree,
        leaf_order=leaf_order,
    )
