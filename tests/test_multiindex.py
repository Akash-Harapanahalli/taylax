"""Tests for MultiIndex and MultiIndexArray."""

import math
import pytest
import jax.numpy as jnp
import numpy as onp

from taylax.multiindex import MultiIndex, MultiIndexArray


# ---------------------------------------------------------------------------
# MultiIndex
# ---------------------------------------------------------------------------


class TestMultiIndex:
    def test_construction(self):
        mi = MultiIndex(1, 2, 3)
        assert mi == (1, 2, 3)
        assert len(mi) == 3

    def test_repr(self):
        mi = MultiIndex(1, 2)
        assert "MultiIndex" in repr(mi)

    def test_add(self):
        a = MultiIndex(1, 2, 3)
        b = MultiIndex(4, 5, 6)
        c = a + b
        assert c == (5, 7, 9)
        assert isinstance(c, MultiIndex)

    def test_sub(self):
        a = MultiIndex(4, 5, 6)
        b = MultiIndex(1, 2, 3)
        c = a - b
        assert c == (3, 3, 3)
        assert isinstance(c, MultiIndex)

    def test_le(self):
        a = MultiIndex(1, 2)
        b = MultiIndex(2, 3)
        c = MultiIndex(1, 3)
        assert a <= b
        assert a <= c
        assert not b <= a

    def test_lt(self):
        a = MultiIndex(1, 2)
        b = MultiIndex(2, 3)
        assert a < b
        assert not b < a
        # Not strictly less if equal in one component
        c = MultiIndex(1, 3)
        assert not a < c  # 1 is not < 1

    def test_ge_gt(self):
        a = MultiIndex(2, 3)
        b = MultiIndex(1, 2)
        assert a >= b
        assert a > b

    def test_abs(self):
        mi = MultiIndex(1, 2, 3)
        assert abs(mi) == 6

    def test_abs_zero(self):
        mi = MultiIndex(0, 0, 0)
        assert abs(mi) == 0

    def test_factorial(self):
        mi = MultiIndex(3, 2, 1)
        assert mi.factorial() == math.factorial(3) * math.factorial(2) * math.factorial(1)

    def test_factorial_zeros(self):
        mi = MultiIndex(0, 0)
        assert mi.factorial() == 1

    def test_inv_factorial(self):
        mi = MultiIndex(3, 2)
        expected = 1.0 / (math.factorial(3) * math.factorial(2))
        assert abs(mi.inv_factorial() - expected) < 1e-12

    def test_binomial(self):
        a = MultiIndex(3, 2)
        b = MultiIndex(1, 1)
        # C(3,1) * C(2,1) = 3 * 2 = 6
        assert a.binomial(b) == 6

    def test_binomial_invalid(self):
        a = MultiIndex(1, 2)
        b = MultiIndex(2, 1)
        with pytest.raises(ValueError):
            a.binomial(b)

    def test_multinomial(self):
        mi = MultiIndex(2, 1)
        # |α|! / α! = 3! / (2! * 1!) = 3
        assert mi.multinomial() == 3

    def test_power(self):
        mi = MultiIndex(2, 3)
        x = [2.0, 3.0]
        # 2^2 * 3^3 = 4 * 27 = 108
        assert mi.power(x) == 108.0

    def test_power_wrong_length(self):
        mi = MultiIndex(1, 2)
        with pytest.raises(ValueError):
            mi.power([1.0])

    def test_add_not_tuple(self):
        mi = MultiIndex(1, 2)
        assert mi.__add__(3) is NotImplemented


# ---------------------------------------------------------------------------
# MultiIndexArray
# ---------------------------------------------------------------------------


class TestMultiIndexArray:
    def test_from_multiindices(self):
        mis = [MultiIndex(0, 0), MultiIndex(1, 0), MultiIndex(0, 1)]
        mia = MultiIndexArray(mis)
        assert len(mia) == 3
        assert mia.d == 2
        assert mia.num_monomials == 3

    def test_from_array(self):
        arr = onp.array([[0, 1, 0], [0, 0, 1]], dtype=onp.int32)
        mia = MultiIndexArray(arr)
        assert mia.d == 2
        assert mia.num_monomials == 3
        assert mia[1] == MultiIndex(1, 0)

    def test_to_jnp(self):
        mis = [MultiIndex(1, 2), MultiIndex(3, 4)]
        mia = MultiIndexArray(mis)
        arr = mia.to_jnp()
        assert arr.shape == (2, 2)
        assert int(arr[0, 0]) == 1
        assert int(arr[1, 1]) == 4

    def test_to_numpy(self):
        mis = [MultiIndex(1, 2)]
        mia = MultiIndexArray(mis)
        arr = mia.to_numpy()
        assert isinstance(arr, onp.ndarray)
        assert arr.shape == (2, 1)

    def test_empty(self):
        mia = MultiIndexArray([])
        assert mia.d == 0
        assert mia.num_monomials == 0
        assert mia.to_jnp().shape == (0, 0)

    def test_repr(self):
        mia = MultiIndexArray([MultiIndex(1, 0)])
        assert "MultiIndexArray" in repr(mia)

    def test_roundtrip_jnp(self):
        mis = [MultiIndex(0, 0), MultiIndex(1, 0), MultiIndex(0, 1), MultiIndex(2, 0)]
        mia = MultiIndexArray(mis)
        arr = mia.to_jnp()
        mia2 = MultiIndexArray(arr)
        assert mia == mia2
