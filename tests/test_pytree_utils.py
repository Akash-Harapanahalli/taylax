"""Tests for pytree utilities: PyTreeShape, pack/unpack, exponent generation."""

import math
import pytest
import jax
import jax.numpy as jnp
import numpy as onp

from taylax.pytree_utils import (
    _is_array_leaf,
    pack_pytree,
    unpack_pytree,
    PyTreeShape,
    normalize_leaf_order,
    leaf_slice,
    max_leaf_order,
    _enumerate_total_degree,
    leaf_total_degree_exponents,
    check_leaf_bounds,
    compute_leaf_order,
    _multiindex_in_leaf_bounds,
)
from taylax.multiindex import MultiIndex, MultiIndexArray


# ---------------------------------------------------------------------------
# _is_array_leaf
# ---------------------------------------------------------------------------


class TestIsArrayLeaf:
    def test_jax_array(self):
        assert _is_array_leaf(jnp.array(1.0))

    def test_numpy_array(self):
        assert _is_array_leaf(onp.array(1.0))

    def test_scalar(self):
        assert not _is_array_leaf(1.0)

    def test_list(self):
        assert not _is_array_leaf([1, 2, 3])


# ---------------------------------------------------------------------------
# pack / unpack roundtrip
# ---------------------------------------------------------------------------


class TestPackUnpack:
    def test_single_leaf(self):
        x = jnp.array([1.0, 2.0, 3.0])
        treedef, leaf_shapes, flat = pack_pytree(x)
        assert leaf_shapes == ((3,),)
        assert flat.shape == (3,)
        restored = unpack_pytree(treedef, leaf_shapes, flat)
        assert jnp.allclose(restored, x)

    def test_scalar_leaf(self):
        x = jnp.array(5.0)
        treedef, leaf_shapes, flat = pack_pytree(x)
        assert leaf_shapes == ((),)
        assert flat.shape == (1,)
        restored = unpack_pytree(treedef, leaf_shapes, flat)
        assert jnp.allclose(restored, jnp.array(5.0))

    def test_multi_leaf_list(self):
        x = [jnp.array([1.0, 2.0]), jnp.array([3.0])]
        treedef, leaf_shapes, flat = pack_pytree(x)
        assert leaf_shapes == ((2,), (1,))
        assert flat.shape == (3,)
        restored = unpack_pytree(treedef, leaf_shapes, flat)
        assert jnp.allclose(restored[0], x[0])
        assert jnp.allclose(restored[1], x[1])

    def test_2d_leaf(self):
        x = jnp.ones((2, 3))
        treedef, leaf_shapes, flat = pack_pytree(x)
        assert leaf_shapes == ((2, 3),)
        assert flat.shape == (6,)
        restored = unpack_pytree(treedef, leaf_shapes, flat)
        assert restored.shape == (2, 3)
        assert jnp.allclose(restored, x)

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="at least one"):
            pack_pytree(())


# ---------------------------------------------------------------------------
# PyTreeShape
# ---------------------------------------------------------------------------


class TestPyTreeShape:
    def test_from_pytree(self):
        x = jnp.array([1.0, 2.0])
        pts = PyTreeShape.from_pytree(x)
        assert pts.flat_size == 2
        assert pts.num_leaves == 1

    def test_flat(self):
        pts = PyTreeShape.flat((3, 4))
        assert pts.flat_size == 12
        assert pts.num_leaves == 1

    def test_immutable(self):
        pts = PyTreeShape.flat((2,))
        with pytest.raises(AttributeError, match="immutable"):
            pts.treedef = None

    def test_eq_hash(self):
        a = PyTreeShape.flat((3,))
        b = PyTreeShape.flat((3,))
        c = PyTreeShape.flat((4,))
        assert a == b
        assert a != c
        assert hash(a) == hash(b)

    def test_unflatten(self):
        pts = PyTreeShape.flat((3,))
        flat = jnp.array([10.0, 20.0, 30.0])
        out = pts.unflatten(flat)
        assert jnp.allclose(out, flat)

    def test_leaf_slice(self):
        x = [jnp.array([1.0, 2.0]), jnp.array([3.0])]
        pts = PyTreeShape.from_pytree(x)
        s0 = pts.leaf_slice(0)
        s1 = pts.leaf_slice(1)
        assert s0 == slice(0, 2)
        assert s1 == slice(2, 3)

    def test_repr(self):
        pts = PyTreeShape.flat((2,))
        assert "PyTreeShape" in repr(pts)

    def test_multi_leaf(self):
        x = [jnp.zeros(2), jnp.zeros(3)]
        pts = PyTreeShape.from_pytree(x)
        assert pts.flat_size == 5
        assert pts.num_leaves == 2


# ---------------------------------------------------------------------------
# normalize_leaf_order
# ---------------------------------------------------------------------------


class TestNormalizeLeafOrder:
    def test_int_broadcast(self):
        treedef = jax.tree_util.tree_structure(jnp.zeros(3))
        lo = normalize_leaf_order(5, treedef, ((3,),))
        assert lo == (5,)

    def test_pytree_order(self):
        domain = [jnp.zeros(2), jnp.zeros(3)]
        treedef = jax.tree_util.tree_structure(domain, is_leaf=_is_array_leaf)
        leaf_shapes = ((2,), (3,))
        lo = normalize_leaf_order([3, 4], treedef, leaf_shapes)
        assert lo == (3, 4)


# ---------------------------------------------------------------------------
# leaf_slice
# ---------------------------------------------------------------------------


class TestLeafSlice:
    def test_single_leaf(self):
        s = leaf_slice(((5,),), 0)
        assert s == slice(0, 5)

    def test_multi_leaf(self):
        shapes = ((2,), (3,), (4,))
        assert leaf_slice(shapes, 0) == slice(0, 2)
        assert leaf_slice(shapes, 1) == slice(2, 5)
        assert leaf_slice(shapes, 2) == slice(5, 9)

    def test_scalar_leaf(self):
        shapes = ((), (3,))
        assert leaf_slice(shapes, 0) == slice(0, 1)
        assert leaf_slice(shapes, 1) == slice(1, 4)


# ---------------------------------------------------------------------------
# max_leaf_order
# ---------------------------------------------------------------------------


class TestMaxLeafOrder:
    def test_basic(self):
        assert max_leaf_order((1, 2), (3, 1)) == (3, 2)

    def test_same(self):
        assert max_leaf_order((2, 2), (2, 2)) == (2, 2)


# ---------------------------------------------------------------------------
# _enumerate_total_degree
# ---------------------------------------------------------------------------


class TestEnumerateTotalDegree:
    def test_dim0(self):
        result = _enumerate_total_degree(0, 3)
        assert result == [()]

    def test_dim1(self):
        result = _enumerate_total_degree(1, 3)
        assert result == [(0,), (1,), (2,), (3,)]

    def test_dim2_order1(self):
        result = _enumerate_total_degree(2, 1)
        # (0,0), (0,1), (1,0)
        assert len(result) == 3
        assert (0, 0) in result
        assert (1, 0) in result
        assert (0, 1) in result

    def test_count_dim2_order3(self):
        # C(d+k, k) = C(5, 3) = 10
        result = _enumerate_total_degree(2, 3)
        assert len(result) == 10


# ---------------------------------------------------------------------------
# leaf_total_degree_exponents
# ---------------------------------------------------------------------------


class TestLeafTotalDegreeExponents:
    def test_single_leaf_1d(self):
        mia = leaf_total_degree_exponents(((2,),), (2,))
        # 2 variables, order 2: C(4,2)=6 monomials
        assert mia.num_monomials == 6
        assert mia.d == 2

    def test_two_leaves(self):
        # leaf0: 1 var, order 2 => exponents 0,1,2
        # leaf1: 1 var, order 1 => exponents 0,1
        # total: 3 * 2 = 6 monomials
        mia = leaf_total_degree_exponents(((1,), (1,)), (2, 1))
        assert mia.num_monomials == 6
        assert mia.d == 2

    def test_caching(self):
        a = leaf_total_degree_exponents(((2,),), (2,))
        b = leaf_total_degree_exponents(((2,),), (2,))
        assert a is b


# ---------------------------------------------------------------------------
# check_leaf_bounds / compute_leaf_order
# ---------------------------------------------------------------------------


class TestCheckLeafBounds:
    def test_basic(self):
        mis = [MultiIndex(0, 0), MultiIndex(1, 0), MultiIndex(0, 1), MultiIndex(2, 0)]
        mia = MultiIndexArray(mis)
        mask = check_leaf_bounds(mia, ((2,),), (2,))
        # All should be within bounds
        assert jnp.all(mask)

    def test_exceeding(self):
        mis = [MultiIndex(0, 0), MultiIndex(3, 0)]
        mia = MultiIndexArray(mis)
        mask = check_leaf_bounds(mia, ((2,),), (2,))
        assert bool(mask[0]) is True
        assert bool(mask[1]) is False

    def test_two_leaves(self):
        mis = [MultiIndex(1, 1)]  # leaf0 var=1, leaf1 var=1
        mia = MultiIndexArray(mis)
        mask = check_leaf_bounds(mia, ((1,), (1,)), (1, 1))
        assert bool(mask[0]) is True

        mis2 = [MultiIndex(2, 0)]  # leaf0 exceeds order 1
        mia2 = MultiIndexArray(mis2)
        mask2 = check_leaf_bounds(mia2, ((1,), (1,)), (1, 1))
        assert bool(mask2[0]) is False


class TestComputeLeafOrder:
    def test_basic(self):
        mis = [MultiIndex(0, 0), MultiIndex(1, 0), MultiIndex(0, 1), MultiIndex(1, 1)]
        mia = MultiIndexArray(mis)
        lo = compute_leaf_order(mia, ((1,), (1,)))
        assert lo == (1, 1)

    def test_higher_order(self):
        mis = [MultiIndex(0, 0), MultiIndex(2, 0), MultiIndex(0, 3)]
        mia = MultiIndexArray(mis)
        lo = compute_leaf_order(mia, ((1,), (1,)))
        assert lo == (2, 3)


# ---------------------------------------------------------------------------
# _multiindex_in_leaf_bounds
# ---------------------------------------------------------------------------


class TestMultiindexInLeafBounds:
    def test_within(self):
        mi = MultiIndex(1, 1)
        assert _multiindex_in_leaf_bounds(mi, ((1,), (1,)), (1, 1)) is True

    def test_exceeding(self):
        mi = MultiIndex(2, 0)
        assert _multiindex_in_leaf_bounds(mi, ((1,), (1,)), (1, 1)) is False

    def test_single_leaf(self):
        mi = MultiIndex(1, 1)
        # total degree = 2, bound = 2, ok
        assert _multiindex_in_leaf_bounds(mi, ((2,),), (2,)) is True
        # total degree = 2, bound = 1, not ok
        assert _multiindex_in_leaf_bounds(mi, ((2,),), (1,)) is False
