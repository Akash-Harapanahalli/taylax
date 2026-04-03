"""Taylor coefficient recurrences for standard univariate functions.

Given input Taylor coefficients x = [x_0, x_1, ..., x_k] of a series
x(t) = x_0 + x_1*t + ... + x_k*t^k, each function computes the output
Taylor coefficients y = [y_0, y_1, ..., y_k] of y(t) = f(x(t)).

These recurrences are the core of univariate composition, shared across
all TensorPolynomial subclasses. Each subclass implements its own
Faa-di-Bruno strategy to combine these scalar coefficients with its
multiindex structure.
"""

from typing import Callable

import jax
import jax.numpy as jnp
from jaxtyping import Array


# ---------------------------------------------------------------------------
# Recurrence implementations
# ---------------------------------------------------------------------------


def exp_taylor(x_coeffs: Array) -> Array:
    """Taylor coefficients of exp(x(t)).

    y_0 = exp(x_0)
    y_k = (1/k) * sum_{j=1}^{k} j * x_j * y_{k-j}
    """
    order = x_coeffs.shape[-1] - 1
    x = [x_coeffs[..., k] for k in range(order + 1)]

    y = [jnp.exp(x[0])]
    for k in range(1, order + 1):
        s = sum(j * x[j] * y[k - j] for j in range(1, k + 1))
        y.append(s / k)

    return jnp.stack(y, axis=-1)


def log_taylor(x_coeffs: Array) -> Array:
    """Taylor coefficients of log(x(t)).

    y_0 = log(x_0)
    y_k = (1/x_0) * (x_k - (1/k) * sum_{j=1}^{k-1} j * y_j * x_{k-j})
    """
    order = x_coeffs.shape[-1] - 1
    x = [x_coeffs[..., k] for k in range(order + 1)]
    x0 = x[0]

    y = [jnp.log(x0)]
    for k in range(1, order + 1):
        s = sum(j * y[j] * x[k - j] for j in range(1, k)) if k > 1 else 0.0
        y.append((x[k] - s / k) / x0)

    return jnp.stack(y, axis=-1)


def log1p_taylor(x_coeffs: Array) -> Array:
    """Taylor coefficients of log(1 + x(t)).

    Delegates to log_taylor with shifted x_0, but overwrites the constant
    term with jnp.log1p(x_0) to preserve precision when x_0 is near 0.
    """
    shifted = x_coeffs.at[..., 0].set(1.0 + x_coeffs[..., 0])
    result = log_taylor(shifted)
    return result.at[..., 0].set(jnp.log1p(x_coeffs[..., 0]))


def sin_cos_taylor(x_coeffs: Array) -> "tuple[Array, Array]":
    """Taylor coefficients of (sin(x(t)), cos(x(t))).

    Coupled recurrence:
    s_0 = sin(x_0), c_0 = cos(x_0)
    s_k = (1/k) * sum_{j=1}^{k} j * x_j * c_{k-j}
    c_k = -(1/k) * sum_{j=1}^{k} j * x_j * s_{k-j}
    """
    order = x_coeffs.shape[-1] - 1
    x = [x_coeffs[..., k] for k in range(order + 1)]

    s = [jnp.sin(x[0])]
    c = [jnp.cos(x[0])]

    for k in range(1, order + 1):
        s_sum = sum(j * x[j] * c[k - j] for j in range(1, k + 1))
        c_sum = sum(j * x[j] * s[k - j] for j in range(1, k + 1))
        s.append(s_sum / k)
        c.append(-c_sum / k)

    return jnp.stack(s, axis=-1), jnp.stack(c, axis=-1)


def sin_taylor(x_coeffs: Array) -> Array:
    """Taylor coefficients of sin(x(t))."""
    return sin_cos_taylor(x_coeffs)[0]


def cos_taylor(x_coeffs: Array) -> Array:
    """Taylor coefficients of cos(x(t))."""
    return sin_cos_taylor(x_coeffs)[1]


def reciprocal_taylor(x_coeffs: Array) -> Array:
    """Taylor coefficients of 1/x(t).

    y_0 = 1/x_0
    y_k = -(1/x_0) * sum_{j=1}^{k} x_j * y_{k-j}
    """
    order = x_coeffs.shape[-1] - 1
    x = [x_coeffs[..., k] for k in range(order + 1)]
    x0 = x[0]

    y = [1.0 / x0]
    for k in range(1, order + 1):
        s = sum(x[j] * y[k - j] for j in range(1, k + 1))
        y.append(-s / x0)

    return jnp.stack(y, axis=-1)


def sqrt_taylor(x_coeffs: Array) -> Array:
    """Taylor coefficients of sqrt(x(t)).

    y_0 = sqrt(x_0)
    y_k = (1/(2*y_0)) * (x_k - sum_{j=1}^{k-1} y_j * y_{k-j})
    """
    order = x_coeffs.shape[-1] - 1
    x = [x_coeffs[..., k] for k in range(order + 1)]
    y0 = jnp.sqrt(x[0])

    y = [y0]
    for k in range(1, order + 1):
        s = sum(y[j] * y[k - j] for j in range(1, k)) if k > 1 else 0.0
        y.append((x[k] - s) / (2.0 * y0))

    return jnp.stack(y, axis=-1)


def tan_taylor(x_coeffs: Array) -> Array:
    """Taylor coefficients of tan(x(t)).

    Computed as sin(x(t)) / cos(x(t)) via series division.
    """
    s_arr, c_arr = sin_cos_taylor(x_coeffs)
    order = x_coeffs.shape[-1] - 1
    s = [s_arr[..., k] for k in range(order + 1)]
    c = [c_arr[..., k] for k in range(order + 1)]
    c0 = c[0]

    t = [s[0] / c0]
    for k in range(1, order + 1):
        acc = sum(c[j] * t[k - j] for j in range(1, k + 1))
        t.append((s[k] - acc) / c0)

    return jnp.stack(t, axis=-1)


def tanh_taylor(x_coeffs: Array) -> Array:
    r"""Taylor coefficients of tanh(x(t)).

    Direct recurrence from the differential equation y' = (1 - y^2) x':

    y_0 = tanh(x_0)
    s_m = sum_{i=0}^{m} y_i * y_{m-i}  (series of y^2)
    y_k = x_k - (1/k) * sum_{j=1}^{k} j * x_j * s_{k-j}

    This avoids the exp(2x)-based formula which overflows for large x_0.
    Uses Python lists to avoid intermediate array copies from .at[].set().
    """
    order = x_coeffs.shape[-1] - 1
    x = [x_coeffs[..., k] for k in range(order + 1)]

    y = [jnp.tanh(x[0])]
    s = [y[0] ** 2]  # s[0] = y_0^2

    for k in range(1, order + 1):
        acc = sum(j * x[j] * s[k - j] for j in range(1, k + 1))
        y_k = x[k] - acc / k
        y.append(y_k)

        s_k = sum(y[i] * y[k - i] for i in range(k + 1))
        s.append(s_k)

    return jnp.stack(y, axis=-1)


def arcsin_taylor(x_coeffs: Array) -> Array:
    r"""Taylor coefficients of arcsin(x(t)).

    Implicit differentiation recurrence from y' * sqrt(1 - x^2) = x':

    Let r = sqrt(1 - x^2) (via sqrt_taylor).
    y_0 = arcsin(x_0)
    y_k = (1/r_0) * (x_k - (1/k) * sum_{j=1}^{k-1} j * y_j * r_{k-j})

    This avoids computing the full reciprocal series.
    """
    order = x_coeffs.shape[-1] - 1
    if order == 0:
        return jnp.arcsin(x_coeffs[..., 0:1])

    x = [x_coeffs[..., k] for k in range(order + 1)]

    # Compute r = sqrt(1 - x^2) series
    x_sq = _series_mul(x_coeffs, x_coeffs, order)
    one_minus_xsq = (-x_sq).at[..., 0].add(1.0)
    r_arr = sqrt_taylor(one_minus_xsq)
    r = [r_arr[..., k] for k in range(order + 1)]
    r0 = r[0]

    y = [jnp.arcsin(x[0])]
    for k in range(1, order + 1):
        acc = sum(j * y[j] * r[k - j] for j in range(1, k)) if k > 1 else 0.0
        y.append((x[k] - acc / k) / r0)

    return jnp.stack(y, axis=-1)


def arctan_taylor(x_coeffs: Array) -> Array:
    r"""Taylor coefficients of arctan(x(t)).

    Implicit differentiation recurrence from y'(1 + x^2) = x':

    Let s = 1 + x^2 (Cauchy product).
    y_0 = arctan(x_0)
    y_k = (1/s_0) * (x_k - (1/k) * sum_{j=1}^{k-1} j * y_j * s_{k-j})

    This avoids computing the full reciprocal series.
    """
    order = x_coeffs.shape[-1] - 1
    if order == 0:
        return jnp.arctan(x_coeffs[..., 0:1])

    x = [x_coeffs[..., k] for k in range(order + 1)]

    # Compute s = 1 + x^2 series (only need up to order)
    x_sq = _series_mul(x_coeffs, x_coeffs, order)
    s_arr = x_sq.at[..., 0].add(1.0)
    s = [s_arr[..., k] for k in range(order + 1)]
    s0 = s[0]

    y = [jnp.arctan(x[0])]
    for k in range(1, order + 1):
        acc = sum(j * y[j] * s[k - j] for j in range(1, k)) if k > 1 else 0.0
        y.append((x[k] - acc / k) / s0)

    return jnp.stack(y, axis=-1)


# ---------------------------------------------------------------------------
# Series arithmetic helpers
# ---------------------------------------------------------------------------


def _series_mul(a: Array, b: Array, max_order: int) -> Array:
    """Truncated series multiplication (Cauchy product).

    Given a = [a_0, ..., a_n] and b = [b_0, ..., b_m],
    computes c_k = sum_{j=0}^{k} a_j * b_{k-j} for k = 0, ..., max_order.
    """
    na = a.shape[-1]
    nb = b.shape[-1]
    coeffs = []
    for k in range(max_order + 1):
        j_lo = max(0, k - nb + 1)
        j_hi = min(k + 1, na)
        if j_lo < j_hi:
            s = a[..., j_lo] * b[..., k - j_lo]
            for j in range(j_lo + 1, j_hi):
                s = s + a[..., j] * b[..., k - j]
        else:
            s = jnp.zeros_like(a[..., 0])
        coeffs.append(s)
    return jnp.stack(coeffs, axis=-1)


def _series_div(num: Array, den: Array) -> Array:
    """Series division: num / den.

    q_0 = num_0 / den_0
    q_k = (1/den_0) * (num_k - sum_{j=1}^{k} den_j * q_{k-j})
    """
    order = num.shape[-1] - 1
    n = [num[..., k] for k in range(order + 1)]
    d = [den[..., k] for k in range(den.shape[-1])]
    d0 = d[0]

    q = [n[0] / d0]
    for k in range(1, order + 1):
        s = sum(d[j] * q[k - j] for j in range(1, min(k + 1, len(d))))
        q.append((n[k] - s) / d0)

    return jnp.stack(q, axis=-1)


def _series_deriv(a: Array) -> Array:
    """Formal derivative of a truncated power series.

    Given a = [a_0, a_1, ..., a_k], returns [a_1, 2*a_2, ..., k*a_k].
    """
    order = a.shape[-1] - 1
    if order == 0:
        return jnp.zeros((*a.shape[:-1], 0), dtype=a.dtype)
    ks = jnp.arange(1, order + 1, dtype=a.dtype)
    return a[..., 1:] * ks


def _series_integrate(da: Array, const: Array) -> Array:
    """Formal anti-derivative of a truncated power series.

    Given da = [da_0, da_1, ..., da_{k-1}] (derivative coefficients) and
    a constant of integration, returns [const, da_0/1, da_1/2, ..., da_{k-1}/k].
    """
    order = da.shape[-1]
    inv_ks = 1.0 / jnp.arange(1, order + 1, dtype=da.dtype)
    integrated = da * inv_ks
    return jnp.concatenate([const[..., None], integrated], axis=-1)


# ---------------------------------------------------------------------------
# Registry and public API
# ---------------------------------------------------------------------------


_univariate_taylor_rules: dict[Callable, Callable] = {}


def register_univariate_rule(func: Callable, rule: Callable) -> None:
    """Register a Taylor coefficient recurrence for a univariate function."""
    _univariate_taylor_rules[func] = rule


def get_univariate_rule(func: Callable) -> "Callable | None":
    """Look up the Taylor recurrence for a function."""
    return _univariate_taylor_rules.get(func)


def taylor_coefficients(func: Callable, c: Array, order: int) -> Array:
    """Compute Taylor coefficients of f at c up to given order.

    Returns [f(c), f'(c)/1!, f''(c)/2!, ..., f^(k)(c)/k!].

    Uses the identity input series [c, 1, 0, ..., 0] and looks up
    the recurrence in the registry.

    Parameters
    ----------
    func : Callable
        Scalar function (must be registered).
    c : Array
        Center value (scalar or batched).
    order : int
        Maximum order.

    Returns
    -------
    Array
        Taylor coefficients, shape (*c.shape, order+1).
    """
    rule = _univariate_taylor_rules.get(func)
    if rule is None:
        raise ValueError(
            f"No Taylor recurrence registered for {func}. "
            f"Registered functions: {list(_univariate_taylor_rules.keys())}"
        )

    # Build identity input series: [c, 1, 0, 0, ..., 0]
    c = jnp.asarray(c)
    x_coeffs = jnp.zeros((*c.shape, order + 1), dtype=c.dtype)
    x_coeffs = x_coeffs.at[..., 0].set(c)
    if order >= 1:
        x_coeffs = x_coeffs.at[..., 1].set(1.0)

    return rule(x_coeffs)


# ---------------------------------------------------------------------------
# Register standard functions
# ---------------------------------------------------------------------------

register_univariate_rule(jnp.exp, exp_taylor)
register_univariate_rule(jnp.log, log_taylor)
register_univariate_rule(jnp.log1p, log1p_taylor)
register_univariate_rule(jnp.sin, sin_taylor)
register_univariate_rule(jnp.cos, cos_taylor)
register_univariate_rule(jnp.tan, tan_taylor)
register_univariate_rule(jnp.tanh, tanh_taylor)
register_univariate_rule(jnp.sqrt, sqrt_taylor)
register_univariate_rule(jnp.arcsin, arcsin_taylor)
register_univariate_rule(jnp.arctan, arctan_taylor)

# Reciprocal (used internally for division)
_reciprocal_func = lambda x: 1.0 / x
register_univariate_rule(_reciprocal_func, reciprocal_taylor)
