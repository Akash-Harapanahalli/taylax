"""PyTree utilities for domain/codomain structure handling.

Provides PyTreeShape (immutable pytree descriptor), pack/unpack functions
for flattening pytrees to 1D arrays, and multi-index exponent generation
with per-leaf degree bounds.
"""

from typing import Tuple
from functools import lru_cache
import math

import jax
import jax.numpy as jnp
import numpy as onp
from jaxtyping import Array, PyTreeDef

from taylax.multiindex import MultiIndex, MultiIndexArray


# ---------------------------------------------------------------------------
# PyTree Helpers
# ---------------------------------------------------------------------------


def _is_array_leaf(x):
    """Check if x is a JAX or numpy array (leaf node in domain pytree)."""
    return isinstance(x, (jax.Array, onp.ndarray))


def pack_pytree(pytree, is_leaf=_is_array_leaf):
    """Extract pytree structure and leaf info, flattening to a 1D array.

    Parameters
    ----------
    pytree : PyTree
        PyTree to flatten.
    is_leaf : callable, optional
        Leaf predicate.

    Returns
    -------
    treedef : jax.tree_util.PyTreeDef
        PyTree structure definition.
    leaf_shapes : tuple[tuple[int, ...], ...]
        Shape of each leaf in tree traversal order.
    flat_array : Array
        Single flattened array containing all leaf data concatenated.
    """
    treedef = jax.tree_util.tree_structure(pytree, is_leaf=is_leaf)
    leaves = jax.tree_util.tree_leaves(pytree, is_leaf=is_leaf)

    if len(leaves) == 0:
        raise ValueError("Pytree must contain at least one array")

    leaf_shapes = tuple(iv.shape for iv in leaves)

    flat = []
    for iv in leaves:
        if iv.shape == ():
            flat.append(iv[None])
        else:
            flat.append(iv.reshape(-1))

    flat_array = jnp.concatenate(flat)
    return treedef, leaf_shapes, flat_array


def unpack_pytree(treedef, leaf_shapes, flat_array):
    """Unflatten a 1D array into a pytree structure.

    Parameters
    ----------
    treedef : jax.tree_util.PyTreeDef
        Target pytree structure.
    leaf_shapes : tuple[tuple[int, ...], ...]
        Shape of each leaf.
    flat_array : Array
        Flattened array to unflatten.

    Returns
    -------
    PyTree[Array]
        Array data reshaped into the pytree structure.
    """
    if len(leaf_shapes) == 1:
        shape = leaf_shapes[0]
        if shape == ():
            return flat_array[0] if flat_array.ndim > 0 else flat_array
        return flat_array.reshape(shape)

    leaves = []
    start = 0
    for shape in leaf_shapes:
        size = math.prod(shape) if shape else 1
        if shape == ():
            leaves.append(flat_array[start])
        else:
            leaves.append(flat_array[start : start + size].reshape(shape))
        start += size

    return jax.tree_util.tree_unflatten(treedef, leaves)


class PyTreeShape:
    """Lightweight, hashable, immutable descriptor for pytree structure.

    Unifies the ``(treedef, leaf_shapes)`` pair used throughout the Taylor
    polynomial codebase.  Used for both input (domain) and output structure.
    """

    __slots__ = ("treedef", "leaf_shapes")

    def __init__(self, treedef: PyTreeDef, leaf_shapes: "tuple[tuple[int, ...], ...]"):
        object.__setattr__(self, "treedef", treedef)
        object.__setattr__(self, "leaf_shapes", tuple(tuple(s) for s in leaf_shapes))

    def __setattr__(self, name, value):
        raise AttributeError("PyTreeShape is immutable")

    # --- Properties ---

    @property
    def flat_size(self) -> int:
        """Total number of scalar elements across all leaves."""
        return sum(math.prod(s) if s else 1 for s in self.leaf_shapes)

    @property
    def num_leaves(self) -> int:
        """Number of leaves in the pytree."""
        return len(self.leaf_shapes)

    # --- Methods ---

    def unflatten(self, flat_array):
        """Reshape a flat array into the pytree structure."""
        return unpack_pytree(self.treedef, self.leaf_shapes, flat_array)

    def leaf_slice(self, idx: int) -> slice:
        """Get contiguous slice for leaf ``idx`` in the flat representation."""
        return leaf_slice(self.leaf_shapes, idx)

    # --- Constructors ---

    @classmethod
    def flat(cls, shape: "tuple[int, ...]") -> "PyTreeShape":
        """Create a PyTreeShape for a single flat leaf with the given shape."""
        dummy = jnp.zeros(shape)
        treedef = jax.tree_util.tree_structure(dummy)
        return cls(treedef, (tuple(shape),))

    @classmethod
    def from_pytree(cls, pytree) -> "PyTreeShape":
        """Extract PyTreeShape from a pytree, discarding data."""
        treedef = jax.tree_util.tree_structure(pytree, is_leaf=_is_array_leaf)
        leaves = jax.tree_util.tree_leaves(pytree, is_leaf=_is_array_leaf)
        leaf_shapes = tuple(leaf.shape for leaf in leaves)
        return cls(treedef, leaf_shapes)

    # --- Hashability (required for JAX aux_data) ---

    def __eq__(self, other):
        if not isinstance(other, PyTreeShape):
            return NotImplemented
        return self.treedef == other.treedef and self.leaf_shapes == other.leaf_shapes

    def __hash__(self):
        return hash((self.treedef, self.leaf_shapes))

    def __repr__(self):
        return f"PyTreeShape(treedef={self.treedef}, leaf_shapes={self.leaf_shapes})"


# ---------------------------------------------------------------------------
# Leaf order utilities
# ---------------------------------------------------------------------------


def normalize_leaf_order(order, domain_treedef, leaf_shapes):
    """Normalize order specification to a per-leaf tuple.

    Parameters
    ----------
    order : int or PyTree[int]
        Order specification. If int, broadcast to all leaves.
    domain_treedef : jax.tree_util.PyTreeDef
        PyTree structure from the domain.
    leaf_shapes : tuple[tuple[int, ...], ...]
        Shape of each leaf.

    Returns
    -------
    leaf_order : tuple[int, ...]
        Total degree bound for each leaf.
    """
    num_leaves = len(leaf_shapes)

    if isinstance(order, int):
        leaf_order = tuple([order] * num_leaves)
    else:
        order_pytree = jax.tree_util.tree_structure(order)
        order_leaves = jax.tree_util.tree_leaves(order)
        if order_pytree != domain_treedef or len(order_leaves) != num_leaves:
            raise ValueError(
                "Order pytree structure must match domain pytree structure, got "
                f"{order_pytree} and {domain_treedef}, and "
                f"{len(order_leaves)} and {num_leaves} leaves respectively"
            )
        leaf_order = tuple(int(o) for o in order_leaves)

    return leaf_order


def leaf_slice(leaf_shapes: "tuple[tuple[int, ...], ...]", leaf_idx: int) -> slice:
    """Get slice for domain variables of a given leaf.

    Parameters
    ----------
    leaf_shapes : tuple[tuple[int, ...], ...]
        Shape of each leaf.
    leaf_idx : int
        Index of the leaf.

    Returns
    -------
    slice
        Slice object for indexing into flat domain variables.
    """
    sizes = [math.prod(s) if s else 1 for s in leaf_shapes]
    start = sum(sizes[:leaf_idx])
    return slice(start, start + sizes[leaf_idx])


def max_leaf_order(a: "tuple[int, ...]", b: "tuple[int, ...]") -> "tuple[int, ...]":
    """Element-wise maximum of two order tuples."""
    return tuple(max(ai, bi) for ai, bi in zip(a, b))


# ---------------------------------------------------------------------------
# Exponent generation
# ---------------------------------------------------------------------------


def _enumerate_total_degree(dim: int, max_deg: int) -> "list[tuple[int, ...]]":
    """Generate all multi-indices in R^dim with total degree <= max_deg.

    Parameters
    ----------
    dim : int
        Number of variables.
    max_deg : int
        Maximum total degree.

    Returns
    -------
    list[tuple[int, ...]]
        List of exponent tuples, each of length dim.
    """
    if dim == 0:
        return [()]
    if dim == 1:
        return [(k,) for k in range(max_deg + 1)]
    result = []
    for first in range(max_deg + 1):
        for rest in _enumerate_total_degree(dim - 1, max_deg - first):
            result.append((first,) + rest)
    return result


@lru_cache(maxsize=128)
def leaf_total_degree_exponents(
    leaf_shapes: "tuple[tuple[int, ...], ...]", leaf_order: "tuple[int, ...]"
) -> MultiIndexArray:
    """Generate exponents with per-leaf total degree bounds.

    For multi-leaf domains, generates all monomials where the total degree
    of exponents for each leaf is bounded separately.

    Parameters
    ----------
    leaf_shapes : tuple[tuple[int, ...], ...]
        Shape of each leaf.
    leaf_order : tuple[int, ...]
        Maximum total degree for each leaf.

    Returns
    -------
    MultiIndexArray
        Tuple of MultiIndex objects, one per monomial.
    """
    from itertools import product

    leaf_sizes = [math.prod(s) if s else 1 for s in leaf_shapes]

    leaf_indices = []
    for size, max_ord in zip(leaf_sizes, leaf_order):
        leaf_indices.append(_enumerate_total_degree(size, max_ord))

    all_exponents = []
    for combo in product(*leaf_indices):
        flat_exp = [e for leaf_exp in combo for e in leaf_exp]
        all_exponents.append(tuple(flat_exp))

    return MultiIndexArray(MultiIndex(*exp) for exp in all_exponents)


def check_leaf_bounds(
    multiindices: MultiIndexArray,
    leaf_shapes: "tuple[tuple[int, ...], ...]",
    leaf_order: "tuple[int, ...]",
) -> Array:
    """Return boolean mask for monomials within per-leaf total degree bounds.

    Parameters
    ----------
    multiindices : MultiIndexArray
        Tuple of MultiIndex objects.
    leaf_shapes : tuple[tuple[int, ...], ...]
        Shape of each leaf.
    leaf_order : tuple[int, ...]
        Maximum total degree for each leaf.

    Returns
    -------
    Array
        Boolean mask of shape (m,), True for monomials within bounds.
    """
    exponents = multiindices.to_jnp()  # (d, m)
    num_leaves = len(leaf_shapes)
    masks = []
    for leaf_idx in range(num_leaves):
        slc = leaf_slice(leaf_shapes, leaf_idx)
        leaf_total = jnp.sum(exponents[slc, :], axis=0)
        masks.append(leaf_total <= leaf_order[leaf_idx])
    return jnp.all(jnp.stack(masks), axis=0)


def compute_leaf_order(
    multiindices: MultiIndexArray, leaf_shapes: "tuple[tuple[int, ...], ...]"
) -> "tuple[int, ...]":
    """Compute per-leaf total degree from a MultiIndexArray.

    Parameters
    ----------
    multiindices : MultiIndexArray
        Tuple of MultiIndex objects.
    leaf_shapes : tuple[tuple[int, ...], ...]
        Shape of each leaf.

    Returns
    -------
    tuple[int, ...]
        Per-leaf total degree bounds inferred from multiindices.
    """
    exponents = multiindices.to_jnp()  # (d, m)
    result = []
    for leaf_idx in range(len(leaf_shapes)):
        slc = leaf_slice(leaf_shapes, leaf_idx)
        leaf_total = jnp.max(jnp.sum(exponents[slc, :], axis=0))
        result.append(int(leaf_total))
    return tuple(result)


def _multiindex_in_leaf_bounds(
    mi: MultiIndex,
    leaf_shapes: "tuple[tuple[int, ...], ...]",
    leaf_order: "tuple[int, ...]",
) -> bool:
    """Pure-Python per-leaf bounds check for a single MultiIndex."""
    for leaf_idx in range(len(leaf_shapes)):
        slc = leaf_slice(leaf_shapes, leaf_idx)
        leaf_total = sum(mi[j] for j in range(slc.start, slc.stop))
        if leaf_total > leaf_order[leaf_idx]:
            return False
    return True
