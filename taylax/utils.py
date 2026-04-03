"""Small utilities for Taylor polynomial manipulation."""

from typing import Tuple

import jax
import jax.numpy as jnp
from jaxtyping import Array

from taylax.multiindex import MultiIndexArray


def inv_fact(n: Array) -> Array:
    """Compute 1/n! element-wise, numerically stable via log-gamma.

    Parameters
    ----------
    n : Array
        Non-negative integer or float array.

    Returns
    -------
    Array
        1/n! for each element.
    """
    return jnp.exp(-jax.lax.lgamma(n + 1.0))


def _merge_taylor_terms(
    coeffs1: Array,
    mia1: MultiIndexArray,
    coeffs2: Array,
    mia2: MultiIndexArray,
) -> "Tuple[Array, MultiIndexArray]":
    """Merge Taylor terms from two polynomials.

    Coeffs have shape (*output_shape, num_monomials).
    Concatenates along the last (monomial) axis.
    """
    coeffs = jnp.concatenate([coeffs1, coeffs2], axis=-1)
    mia = MultiIndexArray(mia1 + mia2)
    return coeffs, mia


def _compact_taylor_terms(
    coeffs: Array, multiindices: MultiIndexArray
) -> "Tuple[Array, MultiIndexArray]":
    """Compact Taylor terms by zeroing negligible coefficients.

    Coeffs have shape (*output_shape, num_monomials).
    """
    original_shape = coeffs.shape
    output_shape = original_shape[:-1]
    num_monomials = original_shape[-1]

    if len(output_shape) == 0:
        norms = jnp.abs(coeffs)
    else:
        flat_coeffs = coeffs.reshape(-1, num_monomials)
        norms = jnp.linalg.norm(flat_coeffs, axis=0)

    nonzero_mask = norms > 1e-12
    coeffs_compact = jnp.where(nonzero_mask, coeffs, 0.0)
    return coeffs_compact, multiindices
