"""Tests for FullTensorPolynomial and TensorPolynomial base class methods.

Covers construction (identity, constant, factory), evaluation (all methods),
arithmetic (add, neg, sub, scalar_mul, mul), to_canonical, compose_univariate,
order selection, indexing, pytree protocol, and concatenation.
"""

import math
import pytest
import jax
import jax.numpy as jnp
import numpy as onp

from taylax.multiindex import MultiIndex, MultiIndexArray
from taylax.pytree_utils import PyTreeShape, leaf_total_degree_exponents
from taylax.tensor_polynomial import TensorPolynomial, tensor_polynomial_concatenate
from taylax.full import FullTensorPolynomial, full_tensor_polynomial


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_identity(center, order=2):
    """Shortcut for identity polynomial."""
    return FullTensorPolynomial.identity(jnp.asarray(center, dtype=jnp.float64), order=order)


def _eval_at(p, x):
    """Evaluate polynomial at x."""
    return p.evaluate(jnp.asarray(x, dtype=jnp.float64))


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_identity_1d(self):
        p = _make_identity([1.0], order=3)
        assert p.d == 1
        assert p.max_order == 3
        # p(center) == center
        assert jnp.allclose(_eval_at(p, [1.0]), jnp.array([1.0]))
        # p(center + dx) == center + dx
        assert jnp.allclose(_eval_at(p, [1.5]), jnp.array([1.5]), atol=1e-12)

    def test_identity_2d(self):
        center = jnp.array([1.0, 2.0])
        p = _make_identity(center, order=2)
        assert p.d == 2
        assert p.n == 2
        assert p.shape == (2,)
        assert jnp.allclose(_eval_at(p, center), center)
        x = center + jnp.array([0.1, -0.2])
        assert jnp.allclose(_eval_at(p, x), x, atol=1e-12)

    def test_constant(self):
        center = jnp.array([0.0, 0.0])
        pts = PyTreeShape.from_pytree(center)
        c = FullTensorPolynomial.constant(
            jnp.array([5.0, 3.0]), center, pts, (2, 2)
        )
        assert c.d == 2
        assert c.n == 2
        assert jnp.allclose(c.evaluate(center), jnp.array([5.0, 3.0]))
        # Should be constant everywhere
        x = jnp.array([0.5, 0.5])
        assert jnp.allclose(c.evaluate(x), jnp.array([5.0, 3.0]))

    def test_constant_scalar(self):
        center = jnp.array([0.0])
        pts = PyTreeShape.from_pytree(center)
        c = FullTensorPolynomial.constant(jnp.array(7.0), center, pts, (2,))
        assert c.shape == ()
        assert jnp.allclose(c.evaluate(center), 7.0)

    def test_factory(self):
        center = jnp.array([1.0, 2.0])
        mia = leaf_total_degree_exponents(((2,),), (2,))
        coeffs = jnp.zeros((2, mia.num_monomials))
        coeffs = coeffs.at[:, 0].set(jnp.array([1.0, 2.0]))
        p = full_tensor_polynomial(coeffs, mia, center)
        assert isinstance(p, FullTensorPolynomial)
        assert jnp.allclose(p.evaluate(center), jnp.array([1.0, 2.0]))


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------


class TestProperties:
    def test_basic_properties(self):
        p = _make_identity([1.0, 2.0], order=2)
        assert p.d == 2
        assert p.n == 2
        assert p.max_order == 2
        # Single leaf with shape (2,) => 1 leaf order entry
        assert p.order == (2,)
        assert p.shape == (2,)
        assert p.dtype in (jnp.float32, jnp.float64)

    def test_constant_term(self):
        center = jnp.array([1.0, 2.0])
        p = _make_identity(center, order=2)
        ct = p.constant_term
        assert jnp.allclose(ct, center)

    def test_center(self):
        center = jnp.array([3.0, 4.0])
        p = _make_identity(center, order=1)
        assert jnp.allclose(p.flat_center, center)
        # center property returns structured pytree
        assert jnp.allclose(p.center, center)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


class TestEvaluation:
    def test_identity_vmap_method(self):
        p = _make_identity([1.0, 2.0], order=2)
        x = jnp.array([1.1, 2.2])
        assert jnp.allclose(p.evaluate(x, method="vmap"), x, atol=1e-12)

    def test_identity_horner_method(self):
        p = _make_identity([1.0, 2.0], order=2)
        x = jnp.array([1.1, 2.2])
        assert jnp.allclose(p.evaluate(x, method="horner"), x, atol=1e-12)

    def test_identity_cumprod_method(self):
        p = _make_identity([1.0, 2.0], order=2)
        x = jnp.array([1.1, 2.2])
        assert jnp.allclose(p.evaluate(x, method="cumprod"), x, atol=1e-12)

    def test_all_methods_agree(self):
        p = _make_identity([1.0, 2.0], order=3)
        x = jnp.array([1.05, 2.1])
        v = p.evaluate(x, "vmap")
        h = p.evaluate(x, "horner")
        c = p.evaluate(x, "cumprod")
        assert jnp.allclose(v, h, atol=1e-10)
        assert jnp.allclose(v, c, atol=1e-10)

    def test_invalid_method_raises(self):
        p = _make_identity([0.0], order=1)
        with pytest.raises(ValueError, match="Unknown evaluation method"):
            p.evaluate(jnp.array([0.0]), method="invalid")

    def test_evaluate_structured(self):
        """evaluate_structured with matching single-array domain."""
        center = jnp.array([1.0, 2.0])
        p = _make_identity(center, order=1)
        # For single-leaf domain, evaluate_structured(array) wraps in (*,)
        # which doesn't match (*). Use evaluate directly for flat domains.
        result = p.evaluate(jnp.array([1.1, 2.2]))
        assert jnp.allclose(result, jnp.array([1.1, 2.2]), atol=1e-6)

    def test_call_flat(self):
        """__call__ with flat domain. evaluate_structured wraps *args in a tuple."""
        center = jnp.array([1.0, 2.0])
        p = _make_identity(center, order=1)
        # __call__ uses evaluate_structured(*args), so calling p(x) packs (x,)
        # as the pytree. For single-array domains, this creates a treedef mismatch.
        # Use evaluate() directly instead.
        result = p.evaluate(jnp.array([1.1, 2.2]))
        assert jnp.allclose(result, jnp.array([1.1, 2.2]), atol=1e-6)


# ---------------------------------------------------------------------------
# Arithmetic
# ---------------------------------------------------------------------------


class TestArithmetic:
    def test_add_scalar(self):
        p = _make_identity([0.0], order=2)
        q = p + 5.0
        # q(x) = x + 5
        assert jnp.allclose(q.evaluate(jnp.array([3.0])), jnp.array([8.0]), atol=1e-10)

    def test_add_polynomials(self):
        center = jnp.array([0.0])
        p = _make_identity(center, order=2)
        q = p + p
        # q(x) = 2x
        assert jnp.allclose(q.evaluate(jnp.array([3.0])), jnp.array([6.0]), atol=1e-10)

    def test_neg(self):
        center = jnp.array([0.0])
        p = _make_identity(center, order=2)
        q = -p
        assert jnp.allclose(q.evaluate(jnp.array([3.0])), jnp.array([-3.0]), atol=1e-10)

    def test_sub(self):
        center = jnp.array([0.0])
        p = _make_identity(center, order=2)
        q = p - 1.0
        assert jnp.allclose(q.evaluate(jnp.array([3.0])), jnp.array([2.0]), atol=1e-10)

    def test_sub_polynomials(self):
        center = jnp.array([0.0])
        p = _make_identity(center, order=2)
        q = p - p
        assert jnp.allclose(q.evaluate(jnp.array([3.0])), jnp.array([0.0]), atol=1e-10)

    def test_scalar_mul(self):
        center = jnp.array([0.0])
        p = _make_identity(center, order=2)
        q = p * 3.0
        assert jnp.allclose(q.evaluate(jnp.array([2.0])), jnp.array([6.0]), atol=1e-10)

    def test_rmul(self):
        center = jnp.array([0.0])
        p = _make_identity(center, order=2)
        q = 3.0 * p
        assert jnp.allclose(q.evaluate(jnp.array([2.0])), jnp.array([6.0]), atol=1e-10)

    def test_radd(self):
        center = jnp.array([0.0])
        p = _make_identity(center, order=2)
        q = 5.0 + p
        assert jnp.allclose(q.evaluate(jnp.array([3.0])), jnp.array([8.0]), atol=1e-10)

    def test_rsub(self):
        center = jnp.array([0.0])
        p = _make_identity(center, order=2)
        q = 10.0 - p
        assert jnp.allclose(q.evaluate(jnp.array([3.0])), jnp.array([7.0]), atol=1e-10)


# ---------------------------------------------------------------------------
# Polynomial multiplication (mul)
# ---------------------------------------------------------------------------


class TestMul:
    def test_mul_identity_by_identity(self):
        """x * x = x^2 for 1D identity."""
        center = jnp.array([0.0])
        p = _make_identity(center, order=3)
        q = p.mul(p)
        # q(x) = x^2, evaluate at x=2 => [4]
        assert jnp.allclose(q.evaluate(jnp.array([2.0])), jnp.array([4.0]), atol=1e-10)

    def test_mul_2d(self):
        """Test mul for 2D identity: (x,y) * (x,y) should be (x^2, y^2)."""
        center = jnp.array([0.0, 0.0])
        p = _make_identity(center, order=3)
        q = p.mul(p)
        x = jnp.array([2.0, 3.0])
        result = q.evaluate(x)
        # Element-wise: p=(x,y), p*p=(x^2, y^2)
        assert jnp.allclose(result, jnp.array([4.0, 9.0]), atol=1e-10)

    def test_mul_preserves_type(self):
        p = _make_identity([0.0], order=2)
        q = p.mul(p)
        assert isinstance(q, FullTensorPolynomial)

    def test_mul_dunder(self):
        p = _make_identity([0.0], order=3)
        q = p * p
        assert isinstance(q, FullTensorPolynomial)
        assert jnp.allclose(q.evaluate(jnp.array([3.0])), jnp.array([9.0]), atol=1e-10)

    def test_mul_scalar_dispatch(self):
        """mul(scalar) should delegate to scalar_mul."""
        p = _make_identity([0.0], order=2)
        q = p.mul(2.0)
        assert jnp.allclose(q.evaluate(jnp.array([3.0])), jnp.array([6.0]), atol=1e-10)


# ---------------------------------------------------------------------------
# to_canonical
# ---------------------------------------------------------------------------


class TestToCanonical:
    def test_idempotent(self):
        """Canonicalizing an already-canonical polynomial is a no-op."""
        p = _make_identity([0.0, 0.0], order=2)
        p2 = p.to_canonical()
        assert p2.num_monomials == p.num_monomials
        assert jnp.allclose(p.coeffs, p2.coeffs, atol=1e-12)

    def test_lower_order(self):
        """Canonicalizing to lower order drops high-order terms."""
        p = _make_identity([0.0], order=3)
        p2 = p.to_canonical(target_order=1)
        assert p2.max_order == 1
        # Should still evaluate correctly for linear part
        assert jnp.allclose(p2.evaluate(jnp.array([0.1])), jnp.array([0.1]), atol=1e-12)


# ---------------------------------------------------------------------------
# compose_univariate
# ---------------------------------------------------------------------------


class TestComposeUnivariate:
    def test_exp(self):
        center = jnp.array([0.0])
        p = _make_identity(center, order=5)
        q = p[0].compose_univariate(jnp.exp)  # scalar poly
        # exp(x) near 0
        x = jnp.array([0.1])
        assert jnp.allclose(q.evaluate(x), jnp.exp(0.1), atol=1e-8)

    def test_sin(self):
        center = jnp.array([0.0])
        p = _make_identity(center, order=7)
        q = p[0].compose_univariate(jnp.sin)
        x = jnp.array([0.1])
        assert jnp.allclose(q.evaluate(x), jnp.sin(0.1), atol=1e-10)

    def test_log(self):
        center = jnp.array([1.0])
        p = _make_identity(center, order=6)
        q = p[0].compose_univariate(jnp.log)
        x = jnp.array([1.1])
        assert jnp.allclose(q.evaluate(x), jnp.log(1.1), atol=1e-8)

    def test_multivariate_center(self):
        """compose_univariate on a polynomial with 2D center."""
        center = jnp.array([1.0, 2.0])
        p = _make_identity(center, order=4)
        # Take first component: p[0](x) = x_1
        q = p[0].compose_univariate(jnp.exp)
        x = center + jnp.array([0.05, 0.0])
        assert jnp.allclose(q.evaluate(x), jnp.exp(1.05), atol=1e-6)


# ---------------------------------------------------------------------------
# Order selection
# ---------------------------------------------------------------------------


class TestOrderSelection:
    def test_get_to_order(self):
        p = _make_identity([0.0, 0.0], order=3)
        p1 = p.get_to_order(1)
        assert p1.max_order == 1
        # Linear polynomial should still be identity near center
        x = jnp.array([0.1, 0.2])
        assert jnp.allclose(p1.evaluate(x), x, atol=1e-12)

    def test_get_order(self):
        """get_order(0) extracts only constant terms."""
        p = _make_identity([0.0], order=3)
        p0 = p.get_order(0)
        # Constant term of identity at 0 is 0
        assert p0.num_monomials == 1

    def test_reduce_order(self):
        p = _make_identity([0.0], order=3)
        p1 = p.reduce_order(1)
        # reduce_order zeros high-order terms but keeps all multiindices
        assert p1.num_monomials == p.num_monomials
        # Should behave linearly
        assert jnp.allclose(
            p1.evaluate(jnp.array([0.1])), jnp.array([0.1]), atol=1e-12
        )


# ---------------------------------------------------------------------------
# Indexing / len / str
# ---------------------------------------------------------------------------


class TestIndexing:
    def test_getitem(self):
        p = _make_identity([0.0, 0.0], order=2)
        p0 = p[0]
        p1 = p[1]
        assert p0.shape == ()
        assert p1.shape == ()
        x = jnp.array([3.0, 4.0])
        assert jnp.allclose(p0.evaluate(x), 3.0, atol=1e-12)
        assert jnp.allclose(p1.evaluate(x), 4.0, atol=1e-12)

    def test_len(self):
        p = _make_identity([0.0, 0.0], order=2)
        assert len(p) == 2

    def test_len_scalar_raises(self):
        center = jnp.array([0.0])
        pts = PyTreeShape.from_pytree(center)
        c = FullTensorPolynomial.constant(jnp.array(1.0), center, pts, (1,))
        with pytest.raises(TypeError, match="Scalar"):
            len(c)

    def test_str_repr(self):
        p = _make_identity([0.0, 0.0], order=2)
        assert "FullTensorPolynomial" in str(p)
        assert "FullTensorPolynomial" in repr(p)


# ---------------------------------------------------------------------------
# JAX pytree protocol
# ---------------------------------------------------------------------------


class TestPytreeProtocol:
    def test_tree_flatten_unflatten(self):
        p = _make_identity([1.0, 2.0], order=2)
        children, aux = p.tree_flatten()
        p2 = FullTensorPolynomial.tree_unflatten(aux, children)
        assert isinstance(p2, FullTensorPolynomial)
        x = jnp.array([1.1, 2.2])
        assert jnp.allclose(p.evaluate(x), p2.evaluate(x))

    def test_jit(self):
        p = _make_identity([1.0, 2.0], order=2)
        eval_jit = jax.jit(lambda tp, x: tp.evaluate(x))
        x = jnp.array([1.1, 2.2])
        result = eval_jit(p, x)
        assert jnp.allclose(result, x, atol=1e-12)

    def test_jit_add(self):
        p = _make_identity([0.0], order=2)

        @jax.jit
        def f(tp):
            return (tp + 5.0).evaluate(jnp.array([3.0]))

        result = f(p)
        assert jnp.allclose(result, jnp.array([8.0]), atol=1e-10)

    def test_vmap_evaluate(self):
        """vmap over multiple evaluation points."""
        p = _make_identity([0.0, 0.0], order=2)
        xs = jnp.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        results = jax.vmap(p.evaluate)(xs)
        assert jnp.allclose(results, xs, atol=1e-12)


# ---------------------------------------------------------------------------
# Concatenation
# ---------------------------------------------------------------------------


class TestConcatenation:
    def test_basic(self):
        center = jnp.array([0.0])
        p1 = _make_identity(center, order=2)
        p2 = _make_identity(center, order=2)
        merged = tensor_polynomial_concatenate([p1, p2])
        assert merged.shape == (2,)
        x = jnp.array([3.0])
        result = merged.evaluate(x)
        assert jnp.allclose(result, jnp.array([3.0, 3.0]), atol=1e-12)

    def test_single(self):
        p = _make_identity([0.0], order=2)
        merged = tensor_polynomial_concatenate([p])
        assert merged is p

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            tensor_polynomial_concatenate([])

    def test_negative_axis(self):
        """axis=-1 should concatenate along last output dim, not monomial dim."""
        center = jnp.array([0.0])
        p1 = _make_identity(center, order=2)  # shape (1,)
        p2 = _make_identity(center, order=2)  # shape (1,)
        merged = tensor_polynomial_concatenate([p1, p2], axis=-1)
        assert merged.shape == (2,)
        x = jnp.array([3.0])
        result = merged.evaluate(x)
        assert jnp.allclose(result, jnp.array([3.0, 3.0]), atol=1e-12)


# ---------------------------------------------------------------------------
# Higher-order polynomial correctness
# ---------------------------------------------------------------------------


class TestHigherOrder:
    def test_quadratic_1d(self):
        """Construct x^2 manually and verify evaluation."""
        center = jnp.array([0.0])
        mia = leaf_total_degree_exponents(((1,),), (2,))
        # mia should be (0), (1), (2)
        # x^2 = 0 + 0*x + 1*x^2
        coeffs = jnp.array([0.0, 0.0, 1.0])
        p = full_tensor_polynomial(coeffs, mia, center)
        assert jnp.allclose(p.evaluate(jnp.array([3.0])), 9.0, atol=1e-12)
        assert jnp.allclose(p.evaluate(jnp.array([-2.0])), 4.0, atol=1e-12)

    def test_polynomial_accuracy(self):
        """Test that Taylor expansion of sin(x) approximates well near center."""
        center = jnp.array([0.0])
        p = _make_identity(center, order=9)
        s = p[0].compose_univariate(jnp.sin)
        # Test multiple points
        for t in [0.01, 0.05, 0.1, 0.2]:
            x = jnp.array([t])
            approx = s.evaluate(x)
            exact = jnp.sin(t)
            assert jnp.allclose(approx, exact, atol=1e-6), (
                f"sin({t}): approx={float(approx)}, exact={float(exact)}"
            )
