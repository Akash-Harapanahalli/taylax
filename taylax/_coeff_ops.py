"""Pure coefficient array operations for Taylor polynomial propagation.

These functions operate on raw JAX arrays (not TensorPolynomial objects)
and are shared between the TP methods and the pjet interpreter.
"""

import jax.numpy as jnp
import numpy as onp


def scatter_to_canonical(coeffs, canonical_indices, valid, num_canonical):
    """Scatter coefficient array into canonical positions.

    Uses .at[].add() for accumulation (handles duplicate target indices
    correctly, e.g., when multiple product terms map to the same monomial).

    Parameters
    ----------
    coeffs : Array, shape (..., m_src)
        Source coefficients.
    canonical_indices : array-like, shape (m_src,)
        Target index for each source monomial (0 where invalid).
    valid : array-like, shape (m_src,)
        Boolean mask — only valid entries are scattered.
    num_canonical : int
        Size of the target canonical set.

    Returns
    -------
    Array, shape (..., num_canonical)
    """
    masked_coeffs = jnp.where(jnp.array(valid), coeffs, 0.0)
    new_coeffs = jnp.zeros((*coeffs.shape[:-1], num_canonical), dtype=coeffs.dtype)
    return new_coeffs.at[..., jnp.asarray(canonical_indices)].add(masked_coeffs)


def mul_coeffs(x_coeffs, y_coeffs, scatter_indices, scatter_valid, num_canonical):
    """Multiply two polynomial coefficient arrays using precomputed scatter.

    Computes the outer product of all monomial pairs, then scatters
    into canonical positions.

    Parameters
    ----------
    x_coeffs : Array, shape (..., m1)
    y_coeffs : Array, shape (..., m2)
    scatter_indices : array-like, shape (m1*m2,)
        Precomputed target canonical index for each product pair.
    scatter_valid : array-like, shape (m1*m2,)
        Boolean mask for valid product terms.
    num_canonical : int
        Number of monomials in the canonical set.

    Returns
    -------
    Array, shape (..., num_canonical)
    """
    broadcast_shape = jnp.broadcast_shapes(x_coeffs.shape[:-1], y_coeffs.shape[:-1])
    m1, m2 = x_coeffs.shape[-1], y_coeffs.shape[-1]
    x_bc = jnp.broadcast_to(x_coeffs, (*broadcast_shape, m1))
    y_bc = jnp.broadcast_to(y_coeffs, (*broadcast_shape, m2))
    all_coeffs = (x_bc[..., :, None] * y_bc[..., None, :]).reshape(
        *broadcast_shape, m1 * m2
    )
    return scatter_to_canonical(all_coeffs, scatter_indices, scatter_valid, num_canonical)


def lift_to_coeff(val, m, dtype=None):
    """Convert a plain value to a coefficient array (constant polynomial).

    Parameters
    ----------
    val : Array, shape (...)
    m : int
        Number of monomials.
    dtype : optional

    Returns
    -------
    Array, shape (..., m)
    """
    val = jnp.asarray(val)
    if dtype is not None:
        val = val.astype(dtype)
    return jnp.zeros((*val.shape, m), dtype=val.dtype).at[..., 0].set(val)


def precompute_mul_scatter(multiindices):
    """Precompute scatter indices for canonical × canonical multiplication.

    For each pair (i, j) of canonical monomials, computes whether their
    product multiindex (α_i + α_j) exists in the canonical set, and if so,
    its position.

    Parameters
    ----------
    multiindices : MultiIndexArray
        The canonical multiindex set.

    Returns
    -------
    scatter_indices : ndarray, shape (m*m,)
        Target canonical index for each product pair (0 where invalid).
    scatter_valid : ndarray, shape (m*m,)
        Boolean mask for valid product pairs.
    """
    m = multiindices.num_monomials
    d = multiindices.d
    exp = multiindices.to_numpy()  # (d, m)

    # All pairwise sums
    product_exp = (exp[:, :, None] + exp[:, None, :]).reshape(d, m * m)

    # Build canonical map: multiindex tuple → position
    canonical_map = {}
    for idx, mi in enumerate(multiindices):
        key = tuple(int(mi[j]) for j in range(d))
        canonical_map[key] = idx

    scatter_indices = onp.zeros(m * m, dtype=onp.intp)
    scatter_valid = onp.zeros(m * m, dtype=onp.bool_)
    for flat_idx in range(m * m):
        key = tuple(int(product_exp[j, flat_idx]) for j in range(d))
        if key in canonical_map:
            scatter_indices[flat_idx] = canonical_map[key]
            scatter_valid[flat_idx] = True

    return scatter_indices, scatter_valid
