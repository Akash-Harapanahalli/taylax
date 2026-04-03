"""Tests for the pjet interpreter.

Covers propagation through: linear functions, quadratic, all registered
univariate functions, composition chains, matrix operations, structural
operations, reductions, non-smooth ops, division, power, jit, and vmap.
"""

import math
import pytest
import jax
import jax.numpy as jnp
import numpy as onp

from taylax import FullTensorPolynomial, pjet


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _identity(center, order=3):
    return FullTensorPolynomial.identity(
        jnp.asarray(center, dtype=jnp.float64), order=order
    )


def _check_pjet(f, center, order=3, dx=0.01, atol=1e-6):
    """Propagate f through pjet and check evaluation near center."""
    center = jnp.asarray(center, dtype=jnp.float64)
    p = _identity(center, order=order)
    result = pjet(f)(p)
    x = center + dx * jnp.ones_like(center)
    approx = result.evaluate(x)
    exact = f(x)
    assert jnp.allclose(approx, exact, atol=atol), (
        f"pjet({f.__name__ if hasattr(f, '__name__') else f}): "
        f"approx={approx}, exact={exact}, diff={jnp.abs(approx - exact)}"
    )
    return result


# ---------------------------------------------------------------------------
# Linear functions
# ---------------------------------------------------------------------------


class TestLinear:
    def test_identity(self):
        _check_pjet(lambda x: x, [1.0, 2.0], atol=1e-12)

    def test_linear_combination(self):
        _check_pjet(lambda x: 2 * x + 1, [1.0, 2.0], atol=1e-10)

    def test_negation(self):
        _check_pjet(lambda x: -x, [1.0, 2.0], atol=1e-12)

    def test_subtraction(self):
        _check_pjet(lambda x: x - jnp.array([1.0, 1.0]), [1.0, 2.0], atol=1e-12)


# ---------------------------------------------------------------------------
# Quadratic / integer powers
# ---------------------------------------------------------------------------


class TestQuadratic:
    def test_square(self):
        _check_pjet(lambda x: x**2, [2.0], order=4, atol=1e-10)

    def test_cube(self):
        _check_pjet(lambda x: x**3, [2.0], order=5, atol=1e-8)

    def test_x_times_x(self):
        """x * x via mul."""
        _check_pjet(lambda x: x * x, [2.0], order=4, atol=1e-10)

    def test_quadratic_2d(self):
        """x[0]^2 + x[1]^2"""
        def f(x):
            return x[0] ** 2 + x[1] ** 2
        center = jnp.array([1.0, 2.0])
        p = _identity(center, order=3)
        result = pjet(f)(p)
        x = center + jnp.array([0.01, 0.02])
        assert jnp.allclose(result.evaluate(x), f(x), atol=1e-8)


# ---------------------------------------------------------------------------
# Univariate functions
# ---------------------------------------------------------------------------


class TestUnivariate:
    @pytest.mark.parametrize(
        "func,center",
        [
            (jnp.exp, [1.0]),
            (jnp.log, [2.0]),
            (jnp.log1p, [0.5]),
            (jnp.sin, [0.5]),
            (jnp.cos, [0.5]),
            (jnp.tan, [0.3]),
            (jnp.tanh, [0.5]),
            (jnp.sqrt, [2.0]),
            (jnp.arcsin, [0.3]),
            (jnp.arctan, [0.5]),
        ],
    )
    def test_univariate(self, func, center):
        _check_pjet(func, center, order=5, dx=0.01, atol=1e-6)

    def test_exp_2d(self):
        """exp applied element-wise to a 2D polynomial."""
        _check_pjet(jnp.exp, [1.0, 2.0], order=4, dx=0.01, atol=1e-5)

    def test_sin_at_zero(self):
        """sin(x) with center at 0."""
        _check_pjet(jnp.sin, [0.0], order=7, dx=0.1, atol=1e-8)


# ---------------------------------------------------------------------------
# Composition chains
# ---------------------------------------------------------------------------


class TestCompositionChains:
    def test_sin_exp(self):
        _check_pjet(lambda x: jnp.sin(jnp.exp(x)), [0.0], order=5, dx=0.01, atol=1e-6)

    def test_exp_sin(self):
        _check_pjet(lambda x: jnp.exp(jnp.sin(x)), [0.0], order=5, dx=0.01, atol=1e-6)

    def test_log_exp(self):
        """log(exp(x)) = x."""
        center = jnp.array([1.0])
        p = _identity(center, order=4)
        result = pjet(lambda x: jnp.log(jnp.exp(x)))(p)
        x = center + jnp.array([0.01])
        assert jnp.allclose(result.evaluate(x), x, atol=1e-6)

    def test_double_composition(self):
        _check_pjet(
            lambda x: jnp.sin(jnp.cos(jnp.exp(x))),
            [0.5], order=4, dx=0.005, atol=1e-4,
        )

    def test_mixed_arithmetic_and_composition(self):
        """2*sin(x) + cos(x)"""
        _check_pjet(
            lambda x: 2.0 * jnp.sin(x) + jnp.cos(x),
            [0.5], order=5, dx=0.01, atol=1e-6,
        )


# ---------------------------------------------------------------------------
# Matrix operations (dot_general / matmul)
# ---------------------------------------------------------------------------


class TestMatOps:
    def test_matmul_A_times_x(self):
        """A @ x where A is a constant matrix."""
        A = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        center = jnp.array([1.0, 1.0])
        p = _identity(center, order=2)
        result = pjet(lambda x: A @ x)(p)
        x = center + jnp.array([0.1, 0.2])
        assert jnp.allclose(result.evaluate(x), A @ x, atol=1e-10)

    def test_matmul_dunder(self):
        """Test __matmul__ dunder method."""
        A = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        center = jnp.array([1.0, 1.0])
        p = _identity(center, order=2)
        result = A @ p
        x = center + jnp.array([0.1, 0.2])
        assert jnp.allclose(result.evaluate(x), A @ x, atol=1e-10)

    def test_dot_product(self):
        """x @ w = dot product."""
        w = jnp.array([2.0, 3.0])
        _check_pjet(lambda x: x @ w, [1.0, 1.0], order=2, dx=0.01, atol=1e-10)


# ---------------------------------------------------------------------------
# Structural operations
# ---------------------------------------------------------------------------


class TestStructural:
    def test_reshape(self):
        """Reshape a 2-element output to (2,1)."""
        def f(x):
            return jnp.reshape(x, (2, 1))
        center = jnp.array([1.0, 2.0])
        p = _identity(center, order=2)
        result = pjet(f)(p)
        x = center + jnp.array([0.1, 0.2])
        assert jnp.allclose(result.evaluate(x), f(x), atol=1e-12)

    def test_slice(self):
        """Slicing first element."""
        def f(x):
            return x[0:1]
        _check_pjet(f, [1.0, 2.0, 3.0], order=2, atol=1e-12)

    def test_concatenate(self):
        """Concatenate x with itself."""
        def f(x):
            return jnp.concatenate([x, x])
        center = jnp.array([1.0, 2.0])
        p = _identity(center, order=2)
        result = pjet(f)(p)
        x = center + jnp.array([0.1, 0.2])
        assert jnp.allclose(result.evaluate(x), f(x), atol=1e-12)

    def test_broadcast(self):
        """Test broadcast: scalar -> vector."""
        def f(x):
            return x[0] + jnp.zeros(3)
        center = jnp.array([5.0])
        p = _identity(center, order=2)
        result = pjet(f)(p)
        x = center + jnp.array([0.1])
        assert jnp.allclose(result.evaluate(x), f(x), atol=1e-12)

    def test_transpose(self):
        """Transpose a (2,3) output."""
        def f(x):
            y = jnp.stack([x, x, x])  # (3,2)
            return y.T  # (2,3)
        center = jnp.array([1.0, 2.0])
        p = _identity(center, order=2)
        result = pjet(f)(p)
        x = center + jnp.array([0.1, 0.2])
        assert jnp.allclose(result.evaluate(x), f(x), atol=1e-12)


# ---------------------------------------------------------------------------
# Reductions
# ---------------------------------------------------------------------------


class TestReductions:
    def test_reduce_sum(self):
        """sum(x)"""
        def f(x):
            return jnp.sum(x)
        _check_pjet(f, [1.0, 2.0, 3.0], order=2, atol=1e-12)

    def test_reduce_sum_axis(self):
        """Sum over axis for matrix output."""
        def f(x):
            y = jnp.stack([x, 2 * x])  # (2, 2)
            return jnp.sum(y, axis=0)  # (2,) = 3*x
        center = jnp.array([1.0, 2.0])
        p = _identity(center, order=2)
        result = pjet(f)(p)
        x = center + jnp.array([0.1, 0.2])
        assert jnp.allclose(result.evaluate(x), f(x), atol=1e-10)

    def test_reduce_max(self):
        """max evaluates at center (non-smooth)."""
        def f(x):
            return jnp.max(x)
        center = jnp.array([1.0, 5.0, 3.0])
        p = _identity(center, order=2)
        result = pjet(f)(p)
        # Should be constant polynomial with value 5.0
        assert jnp.allclose(result.evaluate(center), 5.0, atol=1e-12)

    def test_reduce_min(self):
        """min evaluates at center (non-smooth)."""
        def f(x):
            return jnp.min(x)
        center = jnp.array([1.0, 5.0, 3.0])
        p = _identity(center, order=2)
        result = pjet(f)(p)
        assert jnp.allclose(result.evaluate(center), 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Non-smooth operations (center evaluation)
# ---------------------------------------------------------------------------


class TestNonSmooth:
    def test_abs_preserves_derivatives(self):
        """abs should inherit Taylor coefficients from the active branch."""
        def f(x):
            return jnp.abs(x)
        # For positive center, abs(x) = x, so derivatives are preserved
        center = jnp.array([2.0])
        p = _identity(center, order=2)
        result = pjet(f)(p)
        x = center + jnp.array([0.1])
        assert jnp.allclose(result.evaluate(x), jnp.abs(x), atol=1e-10)

    def test_abs_negative_center(self):
        """abs with negative center: abs(x) = -x, derivatives flip sign."""
        center = jnp.array([-3.0, 2.0])
        p = _identity(center, order=2)
        result = pjet(jnp.abs)(p)
        # Near center: abs([-3+dx, 2+dy]) = [3-dx, 2+dy]
        x = center + jnp.array([0.01, 0.01])
        assert jnp.allclose(result.evaluate(x), jnp.abs(x), atol=1e-10)

    def test_max_preserves_derivatives(self):
        """jnp.maximum should inherit coefficients from the active branch."""
        def f(x):
            return jnp.maximum(x, jnp.array([0.0, 0.0]))
        center = jnp.array([-1.0, 3.0])
        p = _identity(center, order=2)
        result = pjet(f)(p)
        # Component 0: center=-1 < 0, so max selects the constant 0
        # Component 1: center=3 > 0, so max selects x, derivatives preserved
        x = center + jnp.array([0.01, 0.01])
        assert jnp.allclose(result.evaluate(x), jnp.maximum(x, 0.0), atol=1e-10)

    def test_min_preserves_derivatives(self):
        """jnp.minimum should inherit coefficients from the active branch."""
        def f(x):
            return jnp.minimum(x, jnp.array([2.0, 2.0]))
        center = jnp.array([1.0, 3.0])
        p = _identity(center, order=2)
        result = pjet(f)(p)
        # Component 0: center=1 < 2, so min selects x, derivatives preserved
        # Component 1: center=3 > 2, so min selects the constant 2
        x = center + jnp.array([0.01, 0.01])
        assert jnp.allclose(result.evaluate(x), jnp.minimum(x, 2.0), atol=1e-10)


# ---------------------------------------------------------------------------
# Division
# ---------------------------------------------------------------------------


class TestDivision:
    def test_scalar_div(self):
        """x / 2."""
        _check_pjet(lambda x: x / 2.0, [4.0], order=3, atol=1e-10)

    def test_div_by_polynomial(self):
        """1 / x."""
        def f(x):
            return 1.0 / x
        _check_pjet(f, [2.0], order=5, dx=0.01, atol=1e-6)

    def test_ratio(self):
        """sin(x) / x approximation (avoid x=0)."""
        def f(x):
            return jnp.sin(x) / x
        _check_pjet(f, [1.0], order=5, dx=0.01, atol=1e-5)


# ---------------------------------------------------------------------------
# Power
# ---------------------------------------------------------------------------


class TestPower:
    def test_x_pow_2(self):
        """x^2 via pow."""
        def f(x):
            return x ** 2
        _check_pjet(f, [2.0], order=4, atol=1e-8)

    def test_x_pow_half(self):
        """x^0.5 = sqrt(x) via pow."""
        def f(x):
            return x ** 0.5
        _check_pjet(f, [4.0], order=4, dx=0.01, atol=1e-5)


# ---------------------------------------------------------------------------
# JIT compatibility
# ---------------------------------------------------------------------------


class TestJIT:
    def test_jit_pjet(self):
        """pjet result can be jitted."""
        center = jnp.array([1.0, 2.0])
        p = _identity(center, order=3)

        @jax.jit
        def f(tp):
            result = pjet(jnp.sin)(tp)
            return result.evaluate(center + jnp.array([0.01, 0.02]))

        out = f(p)
        expected = jnp.sin(center + jnp.array([0.01, 0.02]))
        assert jnp.allclose(out, expected, atol=1e-6)

    def test_jit_linear(self):
        """JIT of simple linear propagation."""
        center = jnp.array([1.0])
        p = _identity(center, order=2)

        @jax.jit
        def f(tp):
            return pjet(lambda x: 2 * x + 1)(tp).evaluate(jnp.array([1.5]))

        assert jnp.allclose(f(p), jnp.array([4.0]), atol=1e-10)


# ---------------------------------------------------------------------------
# vmap compatibility
# ---------------------------------------------------------------------------


class TestVmap:
    def test_vmap_evaluate_pjet_result(self):
        """vmap over evaluation points after pjet."""
        center = jnp.array([0.0])
        p = _identity(center, order=5)
        result = pjet(jnp.sin)(p)
        xs = jnp.array([[0.01], [0.05], [0.1]])
        out = jax.vmap(result.evaluate)(xs)
        expected = jnp.sin(xs)
        assert jnp.allclose(out, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# Multi-output functions
# ---------------------------------------------------------------------------


class TestMultiOutput:
    def test_vector_function(self):
        """f(x) = [sin(x), cos(x)]"""
        def f(x):
            return jnp.array([jnp.sin(x[0]), jnp.cos(x[0])])
        center = jnp.array([0.5])
        p = _identity(center, order=5)
        result = pjet(f)(p)
        x = center + jnp.array([0.01])
        expected = f(x)
        assert jnp.allclose(result.evaluate(x), expected, atol=1e-6)

    def test_2d_to_2d(self):
        """f: R^2 -> R^2 with mixed operations."""
        def f(x):
            return jnp.array([x[0] + x[1], x[0] * x[1]])
        center = jnp.array([1.0, 2.0])
        p = _identity(center, order=3)
        result = pjet(f)(p)
        x = center + jnp.array([0.01, 0.02])
        assert jnp.allclose(result.evaluate(x), f(x), atol=1e-6)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_constant_function(self):
        """f(x) = 5 (ignores input, returns plain array from pjet)."""
        def f(x):
            return jnp.array([5.0])
        center = jnp.array([1.0])
        p = _identity(center, order=2)
        result = pjet(f)(p)
        # When the function ignores the TP input, pjet may return a plain array
        if hasattr(result, "evaluate"):
            assert jnp.allclose(result.evaluate(center), jnp.array([5.0]))
        else:
            assert jnp.allclose(result, jnp.array([5.0]))

    def test_add_scalar_constant(self):
        """f(x) = x + 10."""
        def f(x):
            return x + 10.0
        _check_pjet(f, [5.0], order=2, atol=1e-12)

    def test_integer_pow_zero(self):
        """x^0 = 1."""
        def f(x):
            return jax.lax.integer_pow(x, 0)
        center = jnp.array([5.0])
        p = _identity(center, order=2)
        result = pjet(f)(p)
        assert jnp.allclose(result.evaluate(center), jnp.array([1.0]))
