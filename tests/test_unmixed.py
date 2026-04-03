"""Tests for UnmixedTensorPolynomial.

Covers construction, evaluation, arithmetic, mul (unmixed projection),
to_canonical, compose_univariate (per-variable 1D decomposition),
pjet propagation, and comparison with FullTensorPolynomial.
"""

import math
import pytest
import jax
import jax.numpy as jnp

from taylax import (
    UnmixedTensorPolynomial,
    unmixed_tensor_polynomial,
    FullTensorPolynomial,
    pjet,
)
from taylax.unmixed import unmixed_exponents, unmixed_leaf_exponents, _is_unmixed
from taylax.multiindex import MultiIndex, MultiIndexArray
from taylax.pytree_utils import PyTreeShape


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_identity(center, order=2):
    return UnmixedTensorPolynomial.identity(jnp.asarray(center), order=order)


# ---------------------------------------------------------------------------
# Unmixed exponent generation
# ---------------------------------------------------------------------------


class TestUnmixedExponents:
    def test_1d(self):
        mia = unmixed_exponents(1, 3)
        # (0,), (1,), (2,), (3,) — same as full for 1D
        assert mia.num_monomials == 4
        assert mia.d == 1

    def test_2d_order2(self):
        mia = unmixed_exponents(2, 2)
        # (0,0), (1,0), (2,0), (0,1), (0,2) => 5
        assert mia.num_monomials == 5
        assert mia.d == 2
        # Check all are unmixed
        for mi in mia:
            assert _is_unmixed(mi)

    def test_3d_order3(self):
        mia = unmixed_exponents(3, 3)
        # d*K + 1 = 3*3 + 1 = 10
        assert mia.num_monomials == 10

    def test_is_unmixed(self):
        assert _is_unmixed(MultiIndex(0, 0, 0))
        assert _is_unmixed(MultiIndex(3, 0, 0))
        assert _is_unmixed(MultiIndex(0, 2, 0))
        assert not _is_unmixed(MultiIndex(1, 1, 0))
        assert not _is_unmixed(MultiIndex(1, 0, 1))

    def test_leaf_exponents(self):
        # 2 leaves of 1 var each, orders (2, 3)
        mia = unmixed_leaf_exponents(((1,), (1,)), (2, 3))
        # constant + 2 for var0 + 3 for var1 = 6
        assert mia.num_monomials == 6


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_identity_1d(self):
        p = _make_identity([0.0], order=3)
        assert p.d == 1
        assert p.max_order == 3
        # 1D unmixed = same as full: d*K+1 = 4 monomials
        assert p.num_monomials == 4
        # p(x) = x
        assert jnp.allclose(p.evaluate(jnp.array([2.0])), jnp.array([2.0]), atol=1e-10)

    def test_identity_2d(self):
        center = jnp.array([1.0, 2.0])
        p = _make_identity(center, order=2)
        assert p.d == 2
        assert p.n == 2
        # 2D unmixed order 2: d*K+1 = 5 monomials
        assert p.num_monomials == 5
        x = center + jnp.array([0.1, 0.2])
        assert jnp.allclose(p.evaluate(x), x, atol=1e-10)

    def test_identity_3d(self):
        center = jnp.array([1.0, 2.0, 3.0])
        p = _make_identity(center, order=3)
        assert p.d == 3
        # d*K+1 = 10
        assert p.num_monomials == 10
        x = center + jnp.array([0.01, 0.02, 0.03])
        assert jnp.allclose(p.evaluate(x), x, atol=1e-10)

    def test_constant(self):
        center = jnp.array([0.0, 0.0])
        pts = PyTreeShape.from_pytree(center)
        c = UnmixedTensorPolynomial.constant(
            jnp.array([5.0, 3.0]), center, pts, (2,)
        )
        assert jnp.allclose(c.evaluate(center), jnp.array([5.0, 3.0]))
        # Should be constant everywhere
        x = jnp.array([0.5, 0.5])
        assert jnp.allclose(c.evaluate(x), jnp.array([5.0, 3.0]))

    def test_factory(self):
        center = jnp.array([1.0, 2.0])
        mia = unmixed_exponents(2, 2)
        coeffs = jnp.zeros((2, mia.num_monomials))
        coeffs = coeffs.at[:, 0].set(jnp.array([1.0, 2.0]))
        p = unmixed_tensor_polynomial(coeffs, mia, center)
        assert isinstance(p, UnmixedTensorPolynomial)

    def test_fewer_monomials_than_full(self):
        """Unmixed should have far fewer monomials than Full for large d."""
        center = jnp.array([0.0] * 5)
        p_unmixed = _make_identity(center, order=3)
        p_full = FullTensorPolynomial.identity(center, order=3)
        # Unmixed: d*K+1 = 5*3+1 = 16
        # Full: C(5+3, 3) = 56
        assert p_unmixed.num_monomials == 16
        assert p_full.num_monomials == 56


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


class TestEvaluation:
    def test_all_methods_agree(self):
        p = _make_identity([1.0, 2.0], order=3)
        x = jnp.array([1.05, 2.1])
        v = p.evaluate(x, "vmap")
        h = p.evaluate(x, "horner")
        c = p.evaluate(x, "cumprod")
        assert jnp.allclose(v, h, atol=1e-6)
        assert jnp.allclose(v, c, atol=1e-6)


# ---------------------------------------------------------------------------
# Arithmetic
# ---------------------------------------------------------------------------


class TestArithmetic:
    def test_add_scalar(self):
        p = _make_identity([0.0], order=2)
        q = p + 5.0
        assert jnp.allclose(q.evaluate(jnp.array([3.0])), jnp.array([8.0]), atol=1e-10)

    def test_add_polynomials(self):
        p = _make_identity([0.0], order=2)
        q = p + p
        assert jnp.allclose(q.evaluate(jnp.array([3.0])), jnp.array([6.0]), atol=1e-10)

    def test_neg(self):
        p = _make_identity([0.0], order=2)
        q = -p
        assert jnp.allclose(q.evaluate(jnp.array([3.0])), jnp.array([-3.0]), atol=1e-10)

    def test_sub(self):
        p = _make_identity([0.0], order=2)
        q = p - 1.0
        assert jnp.allclose(q.evaluate(jnp.array([3.0])), jnp.array([2.0]), atol=1e-10)

    def test_scalar_mul(self):
        p = _make_identity([0.0], order=2)
        q = p * 3.0
        assert jnp.allclose(q.evaluate(jnp.array([2.0])), jnp.array([6.0]), atol=1e-10)


# ---------------------------------------------------------------------------
# Polynomial multiplication
# ---------------------------------------------------------------------------


class TestMul:
    def test_mul_1d(self):
        """x * x = x^2 for 1D identity."""
        p = _make_identity([0.0], order=4)
        q = p.mul(p)
        assert isinstance(q, UnmixedTensorPolynomial)
        assert jnp.allclose(q.evaluate(jnp.array([3.0])), jnp.array([9.0]), atol=1e-6)

    def test_mul_2d_drops_mixed(self):
        """For 2D, (x1, x2) * (x1, x2) should keep (x1^2, x2^2) but drop cross terms."""
        center = jnp.array([0.0, 0.0])
        p = _make_identity(center, order=4)
        q = p.mul(p)
        # At (2, 3): unmixed mul gives (x1^2, x2^2) = (4, 9)
        x = jnp.array([2.0, 3.0])
        result = q.evaluate(x)
        assert jnp.allclose(result, jnp.array([4.0, 9.0]), atol=1e-6)

    def test_mul_preserves_type(self):
        p = _make_identity([0.0], order=2)
        q = p.mul(p)
        assert isinstance(q, UnmixedTensorPolynomial)


# ---------------------------------------------------------------------------
# to_canonical
# ---------------------------------------------------------------------------


class TestToCanonical:
    def test_idempotent(self):
        p = _make_identity([0.0, 0.0], order=2)
        p2 = p.to_canonical()
        assert p2.num_monomials == p.num_monomials
        assert jnp.allclose(p.coeffs, p2.coeffs, atol=1e-10)

    def test_lower_order(self):
        p = _make_identity([0.0], order=3)
        p2 = p.to_canonical(target_order=1)
        assert p2.max_order == 1
        assert jnp.allclose(p2.evaluate(jnp.array([0.1])), jnp.array([0.1]), atol=1e-10)


# ---------------------------------------------------------------------------
# compose_univariate
# ---------------------------------------------------------------------------


class TestComposeUnivariate:
    def test_exp_1d(self):
        center = jnp.array([0.0])
        p = _make_identity(center, order=5)
        q = p[0].compose_univariate(jnp.exp)
        x = jnp.array([0.1])
        assert jnp.allclose(q.evaluate(x), jnp.exp(0.1), atol=1e-6)

    def test_sin_1d(self):
        center = jnp.array([0.0])
        p = _make_identity(center, order=7)
        q = p[0].compose_univariate(jnp.sin)
        x = jnp.array([0.1])
        assert jnp.allclose(q.evaluate(x), jnp.sin(0.1), atol=1e-6)

    def test_exp_2d(self):
        """exp applied element-wise to 2D unmixed polynomial."""
        center = jnp.array([1.0, 2.0])
        p = _make_identity(center, order=5)
        # p[0] = x1, p[1] = x2, both unmixed
        q0 = p[0].compose_univariate(jnp.exp)
        q1 = p[1].compose_univariate(jnp.exp)
        x = center + jnp.array([0.01, 0.02])
        assert jnp.allclose(q0.evaluate(x), jnp.exp(x[0]), atol=1e-5)
        assert jnp.allclose(q1.evaluate(x), jnp.exp(x[1]), atol=1e-5)

    def test_compose_preserves_type(self):
        center = jnp.array([0.0])
        p = _make_identity(center, order=3)
        q = p[0].compose_univariate(jnp.exp)
        assert isinstance(q, UnmixedTensorPolynomial)


# ---------------------------------------------------------------------------
# Comparison with FullTensorPolynomial
# ---------------------------------------------------------------------------


class TestCompareWithFull:
    def test_1d_identical(self):
        """For 1D, unmixed and full should give identical results."""
        center = jnp.array([1.0])
        p_u = UnmixedTensorPolynomial.identity(center, order=5)
        p_f = FullTensorPolynomial.identity(center, order=5)

        # Same number of monomials in 1D
        assert p_u.num_monomials == p_f.num_monomials

        # compose exp
        q_u = p_u[0].compose_univariate(jnp.exp)
        q_f = p_f[0].compose_univariate(jnp.exp)

        x = jnp.array([1.1])
        assert jnp.allclose(q_u.evaluate(x), q_f.evaluate(x), atol=1e-5)

    def test_2d_diagonal_agrees(self):
        """For f(x) that acts independently per-variable, unmixed should agree with full."""
        center = jnp.array([1.0, 2.0])
        p_u = UnmixedTensorPolynomial.identity(center, order=4)
        p_f = FullTensorPolynomial.identity(center, order=4)

        # exp acts element-wise, so along each axis unmixed should match
        q_u = p_u[0].compose_univariate(jnp.exp)
        q_f = p_f[0].compose_univariate(jnp.exp)

        x = center + jnp.array([0.01, 0.0])
        assert jnp.allclose(q_u.evaluate(x), q_f.evaluate(x), atol=1e-4)


# ---------------------------------------------------------------------------
# JAX pytree protocol
# ---------------------------------------------------------------------------


class TestPytreeProtocol:
    def test_tree_flatten_unflatten(self):
        p = _make_identity([1.0, 2.0], order=2)
        children, aux = p.tree_flatten()
        p2 = UnmixedTensorPolynomial.tree_unflatten(aux, children)
        assert isinstance(p2, UnmixedTensorPolynomial)
        x = jnp.array([1.1, 2.2])
        assert jnp.allclose(p.evaluate(x), p2.evaluate(x))

    def test_jit(self):
        p = _make_identity([1.0, 2.0], order=2)
        eval_jit = jax.jit(lambda tp, x: tp.evaluate(x))
        x = jnp.array([1.1, 2.2])
        result = eval_jit(p, x)
        assert jnp.allclose(result, x, atol=1e-10)

    def test_vmap_evaluate(self):
        p = _make_identity([0.0, 0.0], order=2)
        xs = jnp.array([[0.1, 0.2], [0.3, 0.4]])
        results = jax.vmap(p.evaluate)(xs)
        assert jnp.allclose(results, xs, atol=1e-10)


# ---------------------------------------------------------------------------
# pjet integration
# ---------------------------------------------------------------------------


class TestPjet:
    def test_linear(self):
        center = jnp.array([1.0, 2.0])
        p = _make_identity(center, order=2)
        result = pjet(lambda x: 2 * x + 1)(p)
        assert isinstance(result, UnmixedTensorPolynomial)
        x = center + jnp.array([0.01, 0.02])
        assert jnp.allclose(result.evaluate(x), 2 * x + 1, atol=1e-10)

    def test_exp(self):
        center = jnp.array([1.0])
        p = _make_identity(center, order=5)
        result = pjet(jnp.exp)(p)
        assert isinstance(result, UnmixedTensorPolynomial)
        x = center + jnp.array([0.01])
        assert jnp.allclose(result.evaluate(x), jnp.exp(x), atol=1e-5)

    def test_sin(self):
        center = jnp.array([0.5])
        p = _make_identity(center, order=5)
        result = pjet(jnp.sin)(p)
        x = center + jnp.array([0.01])
        assert jnp.allclose(result.evaluate(x), jnp.sin(x), atol=1e-5)

    def test_matmul(self):
        A = jnp.array([[1.0, 2.0], [3.0, 4.0]])
        center = jnp.array([1.0, 1.0])
        p = _make_identity(center, order=2)
        result = pjet(lambda x: A @ x)(p)
        assert isinstance(result, UnmixedTensorPolynomial)
        x = center + jnp.array([0.1, 0.2])
        assert jnp.allclose(result.evaluate(x), A @ x, atol=1e-6)
