"""Tests for univariate Taylor coefficient recurrences.

Each test verifies the recurrence against known Taylor coefficients
computed analytically. Tests use the identity input series [c, 1, 0, ..., 0]
(i.e., x(t) = c + t) so the output is [f(c), f'(c)/1!, f''(c)/2!, ...].
"""

import math
import pytest
import jax
import jax.numpy as jnp

from taylax.univariate import (
    exp_taylor,
    log_taylor,
    log1p_taylor,
    sin_taylor,
    cos_taylor,
    sin_cos_taylor,
    tan_taylor,
    tanh_taylor,
    sqrt_taylor,
    reciprocal_taylor,
    arcsin_taylor,
    arctan_taylor,
    taylor_coefficients,
    _series_mul,
    _series_div,
    _series_deriv,
    _series_integrate,
)


def _identity_series(c, order):
    """Build [c, 1, 0, ..., 0] series."""
    x = jnp.zeros(order + 1)
    x = x.at[0].set(c)
    if order >= 1:
        x = x.at[1].set(1.0)
    return x


def _inv_fact(k):
    return 1.0 / math.factorial(k)


# ---------------------------------------------------------------------------
# Series arithmetic helpers
# ---------------------------------------------------------------------------


class TestSeriesArithmetic:
    def test_series_mul(self):
        # (1 + t) * (1 + t) = 1 + 2t + t^2
        a = jnp.array([1.0, 1.0, 0.0])
        b = jnp.array([1.0, 1.0, 0.0])
        c = _series_mul(a, b, 2)
        assert jnp.allclose(c, jnp.array([1.0, 2.0, 1.0]))

    def test_series_div(self):
        # (1 + 2t + t^2) / (1 + t) = 1 + t
        num = jnp.array([1.0, 2.0, 1.0])
        den = jnp.array([1.0, 1.0, 0.0])
        q = _series_div(num, den)
        assert jnp.allclose(q, jnp.array([1.0, 1.0, 0.0]), atol=1e-12)

    def test_series_deriv(self):
        # d/dt (1 + 2t + 3t^2) = 2 + 6t
        a = jnp.array([1.0, 2.0, 3.0])
        da = _series_deriv(a)
        assert jnp.allclose(da, jnp.array([2.0, 6.0]))

    def test_series_integrate(self):
        # integral of [2, 6] with const=1 => [1, 2, 3]
        da = jnp.array([2.0, 6.0])
        a = _series_integrate(da, jnp.array(1.0))
        assert jnp.allclose(a, jnp.array([1.0, 2.0, 3.0]))


# ---------------------------------------------------------------------------
# exp
# ---------------------------------------------------------------------------


class TestExpTaylor:
    @pytest.mark.parametrize("c", [0.0, 1.0, -0.5, 2.0])
    def test_at_center(self, c):
        order = 6
        x = _identity_series(c, order)
        y = exp_taylor(x)
        e = math.exp(c)
        expected = jnp.array([e * _inv_fact(k) for k in range(order + 1)])
        assert jnp.allclose(y, expected, atol=1e-6)

    def test_order_zero(self):
        x = _identity_series(1.0, 0)
        y = exp_taylor(x)
        assert jnp.allclose(y, jnp.array([math.exp(1.0)]))

    def test_batched(self):
        """Test with batched input (multiple centers)."""
        cs = jnp.array([0.0, 1.0, -1.0])
        order = 4
        x = jnp.zeros((3, order + 1))
        x = x.at[:, 0].set(cs)
        x = x.at[:, 1].set(1.0)
        y = exp_taylor(x)
        for i, c in enumerate([0.0, 1.0, -1.0]):
            e = math.exp(c)
            expected = jnp.array([e * _inv_fact(k) for k in range(order + 1)])
            assert jnp.allclose(y[i], expected, atol=1e-6)


# ---------------------------------------------------------------------------
# log
# ---------------------------------------------------------------------------


class TestLogTaylor:
    @pytest.mark.parametrize("c", [1.0, 2.0, 0.5])
    def test_at_center(self, c):
        order = 6
        x = _identity_series(c, order)
        y = log_taylor(x)
        # log(c+t) Taylor coefficients: log(c), 1/c, -1/(2c^2), 1/(3c^3), ...
        expected = [math.log(c)]
        for k in range(1, order + 1):
            expected.append((-1) ** (k + 1) / (k * c**k))
        assert jnp.allclose(y, jnp.array(expected), atol=1e-6)


class TestLog1pTaylor:
    def test_at_zero(self):
        order = 5
        x = _identity_series(0.0, order)
        y = log1p_taylor(x)
        # log(1+t) at c=0: [0, 1, -1/2, 1/3, -1/4, 1/5]
        expected = [0.0] + [(-1) ** (k + 1) / k for k in range(1, order + 1)]
        assert jnp.allclose(y, jnp.array(expected), atol=1e-10)

    def test_small_x0_precision(self):
        """log1p near 0 should use jnp.log1p for the constant term."""
        order = 3
        eps = 1e-7
        x = jnp.array([eps, 1.0, 0.0, 0.0])
        y = log1p_taylor(x)
        # The constant term should be log1p(eps), not log(1+eps)
        expected_y0 = jnp.log1p(eps)
        assert jnp.allclose(y[0], expected_y0, atol=1e-12)


# ---------------------------------------------------------------------------
# sin / cos
# ---------------------------------------------------------------------------


class TestSinCosTaylor:
    def test_sin_at_zero(self):
        order = 7
        x = _identity_series(0.0, order)
        s, c = sin_cos_taylor(x)
        # sin(t): 0, 1, 0, -1/6, 0, 1/120, 0, -1/5040
        expected_sin = jnp.array([
            0, 1, 0, -_inv_fact(3), 0, _inv_fact(5), 0, -_inv_fact(7)
        ])
        expected_cos = jnp.array([
            1, 0, -_inv_fact(2), 0, _inv_fact(4), 0, -_inv_fact(6), 0
        ])
        assert jnp.allclose(s, expected_sin, atol=1e-10)
        assert jnp.allclose(c, expected_cos, atol=1e-10)

    @pytest.mark.parametrize("c", [0.0, 1.0, math.pi / 4])
    def test_sin_cos_consistency(self, c):
        """sin^2 + cos^2 = 1 at the constant term."""
        order = 5
        x = _identity_series(c, order)
        s, co = sin_cos_taylor(x)
        assert jnp.allclose(s[0] ** 2 + co[0] ** 2, 1.0, atol=1e-12)

    def test_sin_taylor_wrapper(self):
        x = _identity_series(0.0, 3)
        s = sin_taylor(x)
        assert jnp.allclose(s, jnp.array([0, 1, 0, -_inv_fact(3)]), atol=1e-10)

    def test_cos_taylor_wrapper(self):
        x = _identity_series(0.0, 3)
        c = cos_taylor(x)
        assert jnp.allclose(c, jnp.array([1, 0, -_inv_fact(2), 0]), atol=1e-10)

    @pytest.mark.parametrize("c", [0.5, 1.0, -0.3])
    def test_sin_at_nonzero(self, c):
        """Verify sin Taylor coefficients at nonzero center via numerical differentiation."""
        order = 5
        x = _identity_series(c, order)
        s = sin_taylor(x)
        # Check: evaluating the Taylor series at t=0.01 should approximate sin(c+0.01)
        t = 0.01
        approx = sum(float(s[k]) * t**k for k in range(order + 1))
        exact = math.sin(c + t)
        assert abs(approx - exact) < 1e-6


# ---------------------------------------------------------------------------
# tan
# ---------------------------------------------------------------------------


class TestTanTaylor:
    def test_at_zero(self):
        order = 5
        x = _identity_series(0.0, order)
        y = tan_taylor(x)
        # tan(t) at 0: 0, 1, 0, 1/3, 0, 2/15
        expected = jnp.array([0, 1, 0, 1.0 / 3, 0, 2.0 / 15])
        assert jnp.allclose(y, expected, atol=1e-10)

    def test_consistency_with_sin_cos(self):
        """tan = sin / cos."""
        c = 0.3
        order = 5
        x = _identity_series(c, order)
        t_coeffs = tan_taylor(x)
        s, co = sin_cos_taylor(x)
        # Verify: cos * tan = sin (via series multiplication)
        product = _series_mul(co, t_coeffs, order)
        assert jnp.allclose(product, s, atol=1e-8)


# ---------------------------------------------------------------------------
# tanh
# ---------------------------------------------------------------------------


class TestTanhTaylor:
    def test_at_zero(self):
        order = 5
        x = _identity_series(0.0, order)
        y = tanh_taylor(x)
        # tanh(t) at 0: 0, 1, 0, -1/3, 0, 2/15
        expected = jnp.array([0, 1, 0, -1.0 / 3, 0, 2.0 / 15])
        assert jnp.allclose(y, expected, atol=1e-5)

    @pytest.mark.parametrize("c", [0.0, 0.5, -0.5])
    def test_evaluation(self, c):
        order = 6
        x = _identity_series(c, order)
        y = tanh_taylor(x)
        t = 0.01
        approx = sum(float(y[k]) * t**k for k in range(order + 1))
        exact = math.tanh(c + t)
        assert abs(approx - exact) < 1e-6

    @pytest.mark.parametrize("c", [10.0, 50.0, -20.0])
    def test_large_center_no_overflow(self, c):
        """tanh with large center should not produce NaN (overflow test)."""
        order = 4
        x = _identity_series(c, order)
        y = tanh_taylor(x)
        assert jnp.all(jnp.isfinite(y)), f"tanh_taylor at c={c} produced non-finite values: {y}"
        # Constant term should be tanh(c) ≈ ±1
        assert jnp.allclose(y[0], jnp.tanh(c), atol=1e-6)


# ---------------------------------------------------------------------------
# sqrt
# ---------------------------------------------------------------------------


class TestSqrtTaylor:
    def test_at_one(self):
        order = 5
        x = _identity_series(1.0, order)
        y = sqrt_taylor(x)
        # sqrt(1+t): 1, 1/2, -1/8, 1/16, -5/128, 7/256
        expected = [1.0]
        # General: (1/2 choose k) = prod((1/2-j) for j in 0..k-1) / k!
        coeff = 1.0
        for k in range(1, order + 1):
            coeff *= (0.5 - (k - 1)) / k
            expected.append(coeff)
        assert jnp.allclose(y, jnp.array(expected), atol=1e-10)

    @pytest.mark.parametrize("c", [1.0, 4.0, 0.25])
    def test_evaluation(self, c):
        order = 6
        x = _identity_series(c, order)
        y = sqrt_taylor(x)
        t = 0.01
        approx = sum(float(y[k]) * t**k for k in range(order + 1))
        exact = math.sqrt(c + t)
        assert abs(approx - exact) < 1e-6


# ---------------------------------------------------------------------------
# reciprocal
# ---------------------------------------------------------------------------


class TestReciprocalTaylor:
    def test_at_one(self):
        order = 5
        x = _identity_series(1.0, order)
        y = reciprocal_taylor(x)
        # 1/(1+t) = 1 - t + t^2 - t^3 + ...
        expected = jnp.array([(-1.0) ** k for k in range(order + 1)])
        assert jnp.allclose(y, expected, atol=1e-10)

    @pytest.mark.parametrize("c", [1.0, 2.0, 0.5])
    def test_evaluation(self, c):
        order = 6
        x = _identity_series(c, order)
        y = reciprocal_taylor(x)
        t = 0.01
        approx = sum(float(y[k]) * t**k for k in range(order + 1))
        exact = 1.0 / (c + t)
        assert abs(approx - exact) < 1e-6

    def test_reciprocal_times_identity_is_one(self):
        """1/x * x = 1 as power series."""
        order = 5
        c = 2.0
        x = _identity_series(c, order)
        r = reciprocal_taylor(x)
        product = _series_mul(x, r, order)
        expected = jnp.zeros(order + 1).at[0].set(1.0)
        assert jnp.allclose(product, expected, atol=1e-10)


# ---------------------------------------------------------------------------
# arcsin
# ---------------------------------------------------------------------------


class TestArcsinTaylor:
    def test_at_zero(self):
        order = 5
        x = _identity_series(0.0, order)
        y = arcsin_taylor(x)
        # arcsin(t) at 0: 0, 1, 0, 1/6, 0, 3/40
        expected = jnp.array([0, 1, 0, 1.0 / 6, 0, 3.0 / 40])
        assert jnp.allclose(y, expected, atol=1e-5)

    @pytest.mark.parametrize("c", [0.0, 0.3, -0.3])
    def test_evaluation(self, c):
        order = 6
        x = _identity_series(c, order)
        y = arcsin_taylor(x)
        t = 0.005
        approx = sum(float(y[k]) * t**k for k in range(order + 1))
        exact = math.asin(c + t)
        assert abs(approx - exact) < 1e-8, f"arcsin at c={c}: {approx} vs {exact}"


# ---------------------------------------------------------------------------
# arctan
# ---------------------------------------------------------------------------


class TestArctanTaylor:
    def test_at_zero(self):
        order = 5
        x = _identity_series(0.0, order)
        y = arctan_taylor(x)
        # arctan(t) at 0: 0, 1, 0, -1/3, 0, 1/5
        expected = jnp.array([0, 1, 0, -1.0 / 3, 0, 1.0 / 5])
        assert jnp.allclose(y, expected, atol=1e-10)

    @pytest.mark.parametrize("c", [0.0, 0.5, -0.5, 1.0])
    def test_evaluation(self, c):
        order = 6
        x = _identity_series(c, order)
        y = arctan_taylor(x)
        t = 0.01
        approx = sum(float(y[k]) * t**k for k in range(order + 1))
        exact = math.atan(c + t)
        assert abs(approx - exact) < 1e-6


# ---------------------------------------------------------------------------
# taylor_coefficients high-level API
# ---------------------------------------------------------------------------


class TestTaylorCoefficients:
    def test_exp(self):
        c = 1.0
        order = 5
        coeffs = taylor_coefficients(jnp.exp, c, order)
        e = math.exp(c)
        expected = jnp.array([e * _inv_fact(k) for k in range(order + 1)])
        assert jnp.allclose(coeffs, expected, atol=1e-6)

    def test_sin(self):
        coeffs = taylor_coefficients(jnp.sin, 0.0, 5)
        expected = jnp.array([0, 1, 0, -_inv_fact(3), 0, _inv_fact(5)])
        assert jnp.allclose(coeffs, expected, atol=1e-10)

    def test_unknown_function_raises(self):
        with pytest.raises(ValueError, match="No Taylor recurrence"):
            taylor_coefficients(lambda x: x**3, 1.0, 3)

    def test_batched_via_vmap(self):
        """taylor_coefficients should be vmap-friendly."""
        cs = jnp.array([0.0, 1.0, 2.0])
        coeffs = jax.vmap(lambda c: taylor_coefficients(jnp.exp, c, 4))(cs)
        assert coeffs.shape == (3, 5)
        for i, c in enumerate([0.0, 1.0, 2.0]):
            e = math.exp(c)
            expected = jnp.array([e * _inv_fact(k) for k in range(5)])
            assert jnp.allclose(coeffs[i], expected, atol=1e-5)

    def test_all_registered_functions(self):
        """Smoke test: every registered function runs without error."""
        funcs = [jnp.exp, jnp.log, jnp.log1p, jnp.sin, jnp.cos,
                 jnp.tan, jnp.tanh, jnp.sqrt, jnp.arcsin, jnp.arctan]
        centers = [1.0, 1.0, 0.5, 0.5, 0.5,
                   0.3, 0.3, 2.0, 0.3, 0.5]
        for func, c in zip(funcs, centers):
            coeffs = taylor_coefficients(func, c, 4)
            assert coeffs.shape == (5,), f"Failed for {func}"
            # Constant term should match function value
            assert jnp.allclose(coeffs[0], func(c), atol=1e-6), (
                f"Constant term mismatch for {func}: {coeffs[0]} vs {func(c)}"
            )


# ---------------------------------------------------------------------------
# JIT compatibility
# ---------------------------------------------------------------------------


class TestUnivariateJIT:
    def test_exp_jit(self):
        x = _identity_series(1.0, 5)
        y_nojit = exp_taylor(x)
        y_jit = jax.jit(exp_taylor)(x)
        assert jnp.allclose(y_nojit, y_jit)

    def test_taylor_coefficients_jit(self):
        @jax.jit
        def compute(c):
            return taylor_coefficients(jnp.sin, c, 5)
        result = compute(0.0)
        expected = jnp.array([0, 1, 0, -_inv_fact(3), 0, _inv_fact(5)])
        assert jnp.allclose(result, expected, atol=1e-10)
