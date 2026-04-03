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
        """Full outer product multiplication of two polynomials.

        Computes all product multiindices α + β, masks those exceeding
        the order bounds, and canonicalizes.
        """
        if not isinstance(other, TensorPolynomial):
            return self.scalar_mul(other)

        if self.d != other.d:
            raise ValueError(f"Domain dimensions must match: {self.d} vs {other.d}")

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

        leaf_order = max_leaf_order(self.leaf_order, other.leaf_order)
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

        scatter_matrix = jax.nn.one_hot(
            jnp.asarray(source_to_target), num_canonical, dtype=self.dtype
        )

        masked_coeffs = jnp.where(jnp.array(valid), self.coeffs, 0.0)
        new_coeffs = masked_coeffs @ scatter_matrix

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

        1. Get scalar Taylor coefficients from univariate.taylor_coefficients
        2. Horner: result = a_K + z*(a_{K-1} + z*(...))
           where z = p - constant_term, using self.mul at each step.

        Parameters
        ----------
        func : callable
            Scalar function (must be registered in univariate.py).
        max_order : int or tuple[int, ...] or None
            Maximum order for the result.
        """
        per_var_order = max_order if max_order is not None else self.max_order
        if isinstance(per_var_order, tuple):
            order = max(per_var_order)
        else:
            order = per_var_order

        output_shape = self._output_shape
        c = self.constant_term

        n_flat = math.prod(output_shape) if output_shape else 1
        c_flat = c.reshape(-1) if output_shape else c[None]

        # Compute Taylor coefficients for each output component
        coeffs_raw = jax.vmap(lambda ci: taylor_coefficients(func, ci, order))(c_flat)
        # coeffs_raw shape: (n_flat, order+1)

        if output_shape:
            coeffs_raw_shaped = coeffs_raw.reshape(*output_shape, order + 1)
        else:
            coeffs_raw_shaped = coeffs_raw[0]

        z = self - c

        def horner_step(carry, coeff):
            term = self.__class__.constant(
                coeff,
                self.flat_center,
                self.input_pytree,
                self.leaf_order,
            )
            return carry.mul(z, max_order=per_var_order) + term, None

        if output_shape:
            init_coeff = coeffs_raw_shaped[..., order]
            scan_coeffs = jnp.moveaxis(coeffs_raw_shaped[..., :order], -1, 0)[::-1]
        else:
            init_coeff = coeffs_raw_shaped[order]
            scan_coeffs = coeffs_raw_shaped[:order][::-1]

        init = self.__class__.constant(
            init_coeff,
            self.flat_center,
            self.input_pytree,
            self.leaf_order,
        )
        result, _ = lax.scan(horner_step, init, scan_coeffs)

        return result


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
