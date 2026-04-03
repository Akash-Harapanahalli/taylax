"""UnmixedTensorPolynomial — concrete subclass tracking only unmixed multiindices.

Tracks only multiindices where at most one component is nonzero:
(0,...,0), (k,0,...,0), (0,k,...,0), etc. For d variables and order K,
the canonical set has d*K + 1 monomials (linear in d, not exponential).

compose_univariate decomposes into d independent 1D compositions, giving
O(d*K) cost instead of O(K*m^2) for the full Horner scheme.
"""

import math
from functools import lru_cache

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
    max_leaf_order,
    normalize_leaf_order,
)
from taylax.tensor_polynomial import TensorPolynomial
from taylax.univariate import taylor_coefficients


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


def _compose_1d_batch(g_coeffs, b, K):
    """Compose g with per-variable 1D polynomials via Horner's scheme.

    Given g's Taylor coefficients a_k = g^(k)(c)/k! and per-variable
    shifted polynomial coefficients b_{i,k}, computes:

        h(t) = sum_{k=0}^{K} a_k * z(t)^k   (truncated to order K)

    where z(t) = b_1*t + b_2*t^2 + ... + b_K*t^K.

    Uses Horner evaluation: h = a_0 + z*(a_1 + z*(...(a_{K-1} + z*a_K)...)),
    with truncated polynomial multiplication expressed as Python-level
    coefficient loops. Since K is a static int, all loops unroll at JAX
    trace time, producing the same XLA graph as hand-written formulas.

    Parameters
    ----------
    g_coeffs : Array, shape (n_flat, K+1)
        Taylor coefficients of g at the center value.
    b : Array, shape (n_flat, d, K)
        Per-variable shifted polynomial coefficients (degrees 1..K).
    K : int
        Maximum order.

    Returns
    -------
    Array, shape (n_flat, d, K+1)
        Composed Taylor coefficients per variable.
    """
    # a[k] has shape (n_flat, 1) for broadcasting across d
    a = [g_coeffs[:, k:k + 1] for k in range(K + 1)]

    # z[k] = coefficient of t^k: z[0] = 0, z[k] = b_{k} for k >= 1
    z = [jnp.zeros((b.shape[0], b.shape[1]), dtype=b.dtype)]
    for k in range(K):
        z.append(b[..., k])

    # Horner: start with h = a_K, then h = z * h + a_k for k = K-1 .. 0
    h = [jnp.broadcast_to(a[K], (b.shape[0], b.shape[1]))]
    for n in range(1, K + 1):
        h.append(jnp.zeros_like(h[0]))

    for k in range(K - 1, -1, -1):
        # Truncated multiply by z: (z * h)[n] = sum_{j=1}^{n} z[j] * h[n-j]
        # (z[0] = 0 so j starts at 1)
        h_new = [jnp.broadcast_to(a[k], h[0].shape)]
        for n in range(1, K + 1):
            s = z[1] * h[n - 1]
            for j in range(2, n + 1):
                s = s + z[j] * h[n - j]
            h_new.append(s)
        h = h_new

    return jnp.stack(h, axis=-1)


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

        Computes the full outer product of multiindices, then projects
        onto the unmixed canonical set. Mixed product terms (e.g.,
        (1,0) + (0,1) = (1,1)) are discarded.
        """
        if not isinstance(other, TensorPolynomial):
            return self.scalar_mul(other)

        if self.d != other.d:
            raise ValueError(f"Domain dimensions must match: {self.d} vs {other.d}")

        broadcast_shape = jnp.broadcast_shapes(
            self._output_shape, other._output_shape
        )
        d = self.d
        m1 = self.num_monomials
        m2 = other.num_monomials

        # Outer product of multiindices
        exp1 = self.multiindices.to_numpy()[:, :, None]  # (d, m1, 1)
        exp2 = other.multiindices.to_numpy()[:, None, :]  # (d, 1, m2)
        product_exp = (exp1 + exp2).reshape(d, m1 * m2)
        product_mia = MultiIndexArray(product_exp)

        # Outer product of coefficients
        x_coeffs = jnp.broadcast_to(self.coeffs, (*broadcast_shape, m1))
        y_coeffs = jnp.broadcast_to(other.coeffs, (*broadcast_shape, m2))
        all_coeffs = (x_coeffs[..., :, None] * y_coeffs[..., None, :]).reshape(
            *broadcast_shape, m1 * m2
        )

        leaf_order = max_leaf_order(self.leaf_order, other.leaf_order)

        # Build result with product multiindices, then canonicalize
        # to_canonical will scatter only the unmixed terms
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
        scatter_matrix = jax.nn.one_hot(
            jnp.asarray(canonical_indices), num_canonical, dtype=self.dtype
        )
        masked_coeffs = jnp.where(jnp.array(valid), self.coeffs, 0.0)
        new_coeffs = masked_coeffs @ scatter_matrix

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

        Since p has only unmixed terms, write:

            p(x) = c + sum_{i=1}^{d} q_i(x_i - x_{0,i})

        where each q_i is a univariate polynomial in (x_i - center_i).

        Instead of running the full Taylor recurrence d times (once per
        variable), we:
        1. Compute Taylor coefficients a_k = g^(k)(c)/k! once at center
        2. Compose each q_i with g using truncated polynomial arithmetic:
           h(t) = sum_{k=0}^{K} a_k * q_i(t)^k

        For single-leaf uniform-order inputs (the common PINN case), the
        canonical unmixed ordering is perfectly regular: index 1+i*K+(k-1)
        for variable i, degree k. This allows replacing XLA gather/scatter
        with simple slice/concatenate.

        Cost: O(n_flat * K) for the recurrence + O(n_flat * d * K^2) for
        the polynomial compositions.
        """
        per_var_order = max_order if max_order is not None else self.max_order
        if isinstance(per_var_order, tuple):
            order = max(per_var_order)
        else:
            order = per_var_order
        K = order

        output_shape = self._output_shape
        c = self.constant_term  # (*output_shape,)
        d = self.d

        n_flat = math.prod(output_shape) if output_shape else 1
        c_flat = c.reshape(-1) if output_shape else c[None]

        # 1. Compute Taylor coefficients of g at center (once, not d times).
        #    g_coeffs[j, k] = g^(k)(c_j) / k!
        #    taylor_coefficients natively handles batched c via ... indexing,
        #    so we call it directly instead of vmapping over scalars.
        g_coeffs = taylor_coefficients(func, c_flat, K)  # (n_flat, K+1)

        # 2. Extract per-variable shifted coefficients from self.
        #    b[j, i, k-1] = coefficient of (x_i - center_i)^k for output j
        m = self.num_monomials
        leaf_shapes = self._leaf_shapes
        coeffs_flat = self.coeffs.reshape(n_flat, m)  # (n_flat, m)

        # Fast path: single-leaf uniform-order case.
        # Canonical ordering: [constant, var0_deg1, var0_deg2, ..., var0_degK,
        #                      var1_deg1, ..., var{d-1}_degK]
        # So coeffs[:, 1:].reshape(n_flat, d, K) gives per-var coeffs directly.
        uniform_order = len(set(self.leaf_order)) == 1 and K == self.leaf_order[0]
        if uniform_order and m == 1 + d * K:
            var_coeffs = coeffs_flat[:, 1:].reshape(n_flat, d, K)
        else:
            # General case: use index map
            idx_map = onp.zeros((d, K), dtype=onp.intp)
            for i in range(d):
                for k in range(1, K + 1):
                    idx = _unmixed_canonical_index(
                        i, k, leaf_shapes, self.leaf_order
                    )
                    idx_map[i, k - 1] = idx if idx >= 0 else 0
            var_coeffs = coeffs_flat[:, idx_map.reshape(-1)].reshape(
                n_flat, d, K
            )

        # 3. Compose g with each variable's polynomial using power-building.
        result = _compose_1d_batch(g_coeffs, var_coeffs, K)  # (n_flat, d, K+1)

        # 4. Assemble output unmixed polynomial coefficients.
        canonical_mia = unmixed_leaf_exponents(
            self._leaf_shapes, leaf_order=self.leaf_order
        )

        if uniform_order and m == 1 + d * K:
            # Fast path: constant + flat per-variable coefficients
            g_c = result[:, 0, 0:1]  # (n_flat, 1) — constant term g(c)
            per_var_out = result[:, :, 1:].reshape(n_flat, d * K)
            out_coeffs = jnp.concatenate([g_c, per_var_out], axis=-1)
        else:
            # General case: scatter via index map
            num_out = canonical_mia.num_monomials
            out_coeffs = jnp.zeros((n_flat, num_out), dtype=self.dtype)
            out_coeffs = out_coeffs.at[:, 0].set(result[:, 0, 0])
            out_indices = idx_map.reshape(-1)
            values = result[:, :, 1:].reshape(n_flat, -1)
            out_coeffs = out_coeffs.at[:, out_indices].set(values)

        if output_shape:
            out_coeffs = out_coeffs.reshape(*output_shape, m)
        else:
            out_coeffs = out_coeffs[0]

        return UnmixedTensorPolynomial(
            out_coeffs,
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
