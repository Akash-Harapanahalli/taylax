"""Jaxpr interpreter for TensorPolynomial propagation.

Traces JAX functions and propagates raw coefficient arrays through
the computation graph. Static metadata (multiindices, center, scatter
indices) is computed once in PjetConfig; only raw jnp.ndarray
coefficient arrays flow through the interpreter loop.
"""

import dataclasses
from functools import wraps
from typing import Any, Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import lax
from jax._src import ad_util, config, source_info_util
from jax._src.core import (
    Atom,
    Jaxpr,
    Literal,
    Var,
    clean_up_dead_vars,
    last_used,
    typecheck,
)
from jax._src.util import safe_map
from jax.extend.core import Primitive
from jax._src.debugging import debug_callback_p
from jaxtyping import Array
import numpy as onp

from taylax._coeff_ops import (
    lift_to_coeff,
    mul_coeffs,
    precompute_mul_scatter,
    precompute_sparse_mul,
    scatter_to_canonical,
    sparse_mul_coeffs,
)
from taylax.tensor_polynomial import TensorPolynomial, tensor_polynomial_concatenate
from taylax.multiindex import MultiIndex, MultiIndexArray
from taylax.pytree_utils import (
    PyTreeShape,
    check_leaf_bounds,
    max_leaf_order,
)
from taylax.univariate import (
    reciprocal_taylor,
    _reciprocal_func,
)


# ---------------------------------------------------------------------------
# PjetConfig — static metadata computed once before the interpreter loop
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PjetConfig:
    """Pre-computed static metadata for raw-coefficient propagation."""
    cls: type                          # UnmixedTP or FullTP
    multiindices: MultiIndexArray
    flat_center: Array
    input_pytree: PyTreeShape
    leaf_order: tuple
    leaf_shapes: tuple
    num_monomials: int                 # m
    d: int
    max_order: int                     # K = max(leaf_order)
    dtype: "jnp.dtype"
    # Precomputed dense mul scatter (canonical × canonical → canonical)
    mul_scatter_indices: onp.ndarray   # (m*m,)
    mul_scatter_valid: onp.ndarray     # (m*m,)
    # Precomputed sparse mul indices (only valid product pairs)
    sparse_left_idx: onp.ndarray      # (num_valid,)
    sparse_right_idx: onp.ndarray     # (num_valid,)
    sparse_target_idx: onp.ndarray    # (num_valid,)
    # For unmixed fast path
    uniform_order: bool


def _make_config(tp: TensorPolynomial, max_order) -> PjetConfig:
    """Build PjetConfig from a TensorPolynomial and effective max_order."""
    cls = type(tp)
    multiindices = tp.multiindices
    flat_center = tp.flat_center
    input_pytree = tp.input_pytree
    leaf_order = tuple(max_order) if isinstance(max_order, tuple) else tuple(
        max_order for _ in tp.leaf_order
    )
    leaf_shapes = tp._leaf_shapes
    m = tp.num_monomials
    d = tp.d
    K = max(leaf_order)
    dtype = tp.dtype

    scatter_indices, scatter_valid = precompute_mul_scatter(multiindices)
    sparse_left, sparse_right, sparse_target = precompute_sparse_mul(multiindices)

    uniform_order = len(set(leaf_order)) == 1

    return PjetConfig(
        cls=cls, multiindices=multiindices, flat_center=flat_center,
        input_pytree=input_pytree, leaf_order=leaf_order,
        leaf_shapes=leaf_shapes, num_monomials=m, d=d, max_order=K,
        dtype=dtype, mul_scatter_indices=scatter_indices,
        mul_scatter_valid=scatter_valid,
        sparse_left_idx=sparse_left, sparse_right_idx=sparse_right,
        sparse_target_idx=sparse_target, uniform_order=uniform_order,
    )


def _wrap_tp(coeffs: Array, cfg: PjetConfig) -> TensorPolynomial:
    """Wrap a raw coefficient array back into a TensorPolynomial."""
    return cfg.cls(
        coeffs,
        cfg.multiindices,
        cfg.flat_center,
        input_pytree=cfg.input_pytree,
        output_pytree=PyTreeShape.flat(coeffs.shape[:-1]),
        leaf_order=cfg.leaf_order,
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

tp_registry: dict[Primitive, Callable] = {}
_needs_max_order: set[Primitive] = set()

# Map from JAX primitive to the Python callable for univariate composition
_univariate_prim_to_func: dict[Primitive, Callable] = {}


def is_tensor_polynomial(x) -> bool:
    return isinstance(x, TensorPolynomial)


# ---------------------------------------------------------------------------
# Interpreter
# ---------------------------------------------------------------------------


def pjet(
    f: Callable[..., jax.Array],
    *,
    max_order: "int | tuple[int, ...] | None" = None,
) -> Callable[..., TensorPolynomial]:
    """Creates a Natural Taylor Polynomial Function of *f*.

    Propagates TensorPolynomial arguments through *f* by interpreting
    the traced Jaxpr. High-order terms beyond max_order are silently
    discarded.

    Parameters
    ----------
    f : Callable
        Function to transform.
    max_order : int, tuple[int, ...], or None
        Maximum polynomial order. If None, inferred from inputs.
    """

    @wraps(f)
    def wrapped(*args, **kwargs) -> TensorPolynomial:
        tp_args = [
            a
            for a in jax.tree_util.tree_leaves(args, is_leaf=is_tensor_polynomial)
            if is_tensor_polynomial(a)
        ]

        if not tp_args:
            return f(*args, **kwargs)

        if len(tp_args) == 1:
            tp_concat = tp_args[0]
        else:
            tp_concat = tensor_polynomial_concatenate(tp_args)
        output_pytree = tp_concat.output_pytree

        if max_order is not None:
            if isinstance(max_order, int):
                effective_order = tuple(max_order for _ in tp_concat.leaf_order)
            else:
                effective_order = tuple(max_order)
        else:
            effective_order = tp_concat.leaf_order

        def f_tp(*tp_leaves):
            full_args = []
            leaf_idx = 0
            for i in range(len(args)):
                if is_tensor_polynomial(args[i]):
                    n = args[i].output_pytree.num_leaves
                    if n == 1:
                        full_args.append(tp_leaves[leaf_idx])
                        leaf_idx += 1
                    else:
                        leaves = tp_leaves[leaf_idx : leaf_idx + n]
                        reconstructed = args[i].output_pytree.treedef.unflatten(leaves)
                        if len(args) == 1 and isinstance(reconstructed, (list, tuple)):
                            full_args.extend(reconstructed)
                        else:
                            full_args.append(reconstructed)
                        leaf_idx += n
                else:
                    full_args.append(args[i])
            return f(*full_args, **kwargs)

        rep_args = tuple(jnp.zeros(shape) for shape in output_pytree.leaf_shapes)
        closed_jaxpr = eqx.filter_make_jaxpr(f_tp)(*rep_args)[0]

        out = pjet_jaxpr(
            closed_jaxpr.jaxpr,
            closed_jaxpr.literals,
            tp_concat,
            max_order=effective_order,
            output_pytree=output_pytree,
        )

        if len(out) == 1:
            return out[0]
        return out

    return wrapped


def pjet_jaxpr(
    jaxpr: Jaxpr,
    consts,
    *args,
    max_order: "int | tuple[int, ...]" = 2,
    propagate_source_info: bool = True,
    output_pytree: "PyTreeShape | None" = None,
) -> list[Any]:
    """Interpreter for Jaxpr — propagates raw coefficient arrays.

    Static metadata is precomputed in PjetConfig. Only raw jnp.ndarray
    coefficient arrays (shape ``(*output, m)``) flow through the env.
    TensorPolynomial objects are reconstructed only at final output.
    """

    # --- Build config from first TP argument ---
    tp_arg = None
    if output_pytree is not None:
        tp_arg = args[0]
    else:
        for a in args:
            if is_tensor_polynomial(a):
                tp_arg = a
                break
    if tp_arg is None:
        raise ValueError("pjet_jaxpr requires at least one TensorPolynomial input")

    cfg = _make_config(tp_arg, max_order)
    m = cfg.num_monomials

    # --- Track which Vars hold coefficient arrays ---
    coeff_vars: set = set()

    def read(v: Atom) -> Any:
        return v.val if isinstance(v, Literal) else env[v]

    def write(v: Var, val: Any) -> None:
        if config.enable_checks.value and not config.dynamic_shapes.value:
            assert typecheck(v.aval, val), (v.aval, val)
        env[v] = val

    env: dict[Var, Any] = {}
    safe_map(write, jaxpr.constvars, consts)

    # Write inputs: store raw coefficient arrays, mark as coeff_vars
    if output_pytree is not None:
        tp = args[0]
        for i, v in enumerate(jaxpr.invars):
            slc = output_pytree.leaf_slice(i)
            sliced_tp = tp[slc]
            write(v, sliced_tp.coeffs)
            coeff_vars.add(v)
    else:
        for v, a in zip(jaxpr.invars, args):
            if is_tensor_polynomial(a):
                write(v, a.coeffs)
                coeff_vars.add(v)
            else:
                write(v, a)

    lu = last_used(jaxpr)

    for eqn in jaxpr.eqns:
        bind_params = eqn.primitive.get_bind_params(eqn.params)
        name_stack = source_info_util.current_name_stack() + eqn.source_info.name_stack
        traceback = eqn.source_info.traceback if propagate_source_info else None

        with source_info_util.user_context(traceback, name_stack=name_stack):
            invars_raw = safe_map(read, eqn.invars)
            is_c = tuple(
                (isinstance(iv, Var) and iv in coeff_vars) for iv in eqn.invars
            )

            if any(is_c):
                handler = _resolve_handler(eqn.primitive)
                if handler is None:
                    raise NotImplementedError(
                        f"{eqn.primitive} (name: {eqn.primitive.name}) "
                        f"not in tp_registry"
                    )
                ans = handler(*invars_raw, _is_coeff=is_c, _cfg=cfg, **bind_params)

                # Handlers return (result, out_is_coeff) or
                # ([results], [out_is_coeff]) for multiple_results
                if eqn.primitive.multiple_results:
                    results, out_flags = ans
                    safe_map(write, eqn.outvars, results)
                    for v, flag in zip(eqn.outvars, out_flags):
                        if flag:
                            coeff_vars.add(v)
                else:
                    result, out_flag = ans
                    write(eqn.outvars[0], result)
                    if out_flag:
                        coeff_vars.add(eqn.outvars[0])
            else:
                ans = eqn.primitive.bind(*invars_raw, **bind_params)
                if eqn.primitive.multiple_results:
                    safe_map(write, eqn.outvars, ans)
                else:
                    write(eqn.outvars[0], ans)

        clean_up_dead_vars(eqn, env, lu)

    # Wrap outputs back into TensorPolynomials
    outputs = []
    for v in jaxpr.outvars:
        val = read(v)
        if isinstance(v, Var) and v in coeff_vars:
            outputs.append(_wrap_tp(val, cfg))
        else:
            outputs.append(val)
    return outputs


def _resolve_handler(primitive: Primitive):
    """Look up handler by object identity, then by name as fallback."""
    handler = tp_registry.get(primitive)
    if handler is not None:
        return handler
    for prim, h in tp_registry.items():
        if prim.name == primitive.name:
            tp_registry[primitive] = h
            return h
    return None


# ---------------------------------------------------------------------------
# Helper: lift non-coefficient args to coefficient arrays
# ---------------------------------------------------------------------------


def _lift(arg, is_c, m, dtype):
    """If arg is not a coefficient array, lift it to one (constant poly)."""
    if is_c:
        return arg
    return lift_to_coeff(arg, m, dtype)


# ---------------------------------------------------------------------------
# Passthrough / structural operations
# ---------------------------------------------------------------------------


def _make_passthrough(primitive: Primitive):
    """Handler that applies the primitive to coefficients directly."""

    def _handler(*args, _is_coeff, _cfg, **kwargs):
        return primitive.bind(*args, **kwargs), any(_is_coeff)

    tp_registry[primitive] = _handler


_make_passthrough(lax.copy_p)
_make_passthrough(lax.iota_p)
_make_passthrough(lax.convert_element_type_p)
_make_passthrough(debug_callback_p)


# --- Structural operations ---


def _make_structural(primitive, adapt_kwargs):
    """Factory for structural operations that preserve polynomial structure."""

    def _handler(*args, _is_coeff, _cfg, **kwargs):
        m = _cfg.num_monomials
        adapted = adapt_kwargs(kwargs, m, args[0].ndim - 1 if _is_coeff[0] else None)
        lifted = [_lift(a, ic, m, _cfg.dtype) for a, ic in zip(args, _is_coeff)]
        result = primitive.bind(*lifted, **adapted)
        return result, True

    tp_registry[primitive] = _handler


def _adapt_reshape(kwargs, m, output_rank):
    kw = {**kwargs, "new_sizes": (*kwargs["new_sizes"], m)}
    if kwargs.get("dimensions") is not None:
        kw["dimensions"] = (*kwargs["dimensions"], output_rank)
    return kw


def _adapt_transpose(kwargs, m, output_rank):
    return {**kwargs, "permutation": (*kwargs["permutation"], output_rank)}


def _adapt_squeeze(kwargs, m, output_rank):
    return kwargs


def _adapt_broadcast_in_dim(kwargs, m, output_rank):
    shape = kwargs["shape"]
    return {
        **kwargs,
        "shape": (*shape, m),
        "broadcast_dimensions": (*kwargs["broadcast_dimensions"], len(shape)),
    }


def _adapt_slice(kwargs, m, output_rank):
    kw = {
        **kwargs,
        "start_indices": (*kwargs["start_indices"], 0),
        "limit_indices": (*kwargs["limit_indices"], m),
    }
    if kwargs.get("strides") is not None:
        kw["strides"] = (*kwargs["strides"], 1)
    return kw


def _adapt_concatenate(kwargs, m, output_rank):
    return kwargs


_make_structural(lax.reshape_p, _adapt_reshape)
_make_structural(lax.transpose_p, _adapt_transpose)
_make_structural(lax.squeeze_p, _adapt_squeeze)
_make_structural(lax.broadcast_in_dim_p, _adapt_broadcast_in_dim)
_make_structural(lax.slice_p, _adapt_slice)
_make_structural(lax.concatenate_p, _adapt_concatenate)


# --- Pad ---


def _handle_pad(*args, _is_coeff, _cfg, padding_config):
    operand, padding_value = args
    if not any(_is_coeff):
        return lax.pad(operand, padding_value, padding_config), False

    m = _cfg.num_monomials
    op_coeffs = operand if _is_coeff[0] else lift_to_coeff(operand, m, _cfg.dtype)

    if _is_coeff[1]:
        pv_coeffs = padding_value
    else:
        pv_arr = jnp.asarray(padding_value)
        pv_coeffs = jnp.zeros(m, dtype=pv_arr.dtype).at[0].set(pv_arr)

    new_coeffs = jax.vmap(
        lax.pad, in_axes=(-1, 0, None), out_axes=-1
    )(op_coeffs, pv_coeffs, padding_config)

    return new_coeffs, True


tp_registry[lax.pad_p] = _handle_pad


# --- Dynamic slice ---


def _handle_dynamic_slice(x, *start_indices, _is_coeff, _cfg, slice_sizes):
    if not _is_coeff[0]:
        return lax.dynamic_slice_p.bind(x, *start_indices, slice_sizes=slice_sizes), False
    m = _cfg.num_monomials
    new_coeffs = lax.dynamic_slice_p.bind(
        x, *start_indices, 0, slice_sizes=(*slice_sizes, m)
    )
    return new_coeffs, True


tp_registry[lax.dynamic_slice_p] = _handle_dynamic_slice


# --- Scatter operations ---


def _make_scatter_linear(primitive):
    """Factory for linear scatter operations (scatter, scatter_add)."""

    def _handler(operand, scatter_indices, updates, *, _is_coeff, _cfg,
                 dimension_numbers, **kwargs):
        op_is_c = _is_coeff[0]
        upd_is_c = _is_coeff[2]  # args are: operand, scatter_indices, updates
        if not op_is_c and not upd_is_c:
            return primitive.bind(
                operand, scatter_indices, updates,
                dimension_numbers=dimension_numbers, **kwargs,
            ), False

        m = _cfg.num_monomials
        op_coeffs = operand if op_is_c else lift_to_coeff(operand, m, _cfg.dtype)
        upd_coeffs = updates if upd_is_c else lift_to_coeff(updates, m, _cfg.dtype)

        dn = dimension_numbers
        mono_ax = upd_coeffs.ndim - 1
        new_dn = lax.ScatterDimensionNumbers(
            update_window_dims=(*dn.update_window_dims, mono_ax),
            inserted_window_dims=dn.inserted_window_dims,
            scatter_dims_to_operand_dims=dn.scatter_dims_to_operand_dims,
            operand_batching_dims=dn.operand_batching_dims,
            scatter_indices_batching_dims=dn.scatter_indices_batching_dims,
        )

        new_coeffs = primitive.bind(
            op_coeffs, scatter_indices, upd_coeffs,
            dimension_numbers=new_dn, **kwargs,
        )
        return new_coeffs, True

    tp_registry[primitive] = _handler


_make_scatter_linear(lax.scatter_p)
_make_scatter_linear(lax.scatter_add_p)


def _make_scatter_nonlinear(primitive):
    """Factory for non-linear scatter ops (scatter_max, scatter_min)."""

    def _handler(operand, scatter_indices, updates, *, _is_coeff, _cfg,
                 dimension_numbers, **kwargs):
        op_is_c = _is_coeff[0]
        upd_is_c = _is_coeff[2]
        if not op_is_c and not upd_is_c:
            return primitive.bind(
                operand, scatter_indices, updates,
                dimension_numbers=dimension_numbers, **kwargs,
            ), False

        m = _cfg.num_monomials
        op_val = operand[..., 0] if op_is_c else jnp.asarray(operand)
        upd_val = updates[..., 0] if upd_is_c else jnp.asarray(updates)

        result = primitive.bind(
            op_val, scatter_indices, upd_val,
            dimension_numbers=dimension_numbers, **kwargs,
        )
        return lift_to_coeff(result, m, _cfg.dtype), True

    tp_registry[primitive] = _handler


_make_scatter_nonlinear(lax.scatter_max_p)
_make_scatter_nonlinear(lax.scatter_min_p)


# --- select_n ---


def _handle_select_n(pred, *cases, _is_coeff, _cfg):
    case_is_c = _is_coeff[1:]  # first arg is pred
    if not any(case_is_c):
        return lax.select_n_p.bind(pred, *cases), False

    m = _cfg.num_monomials
    pred_bc = jnp.broadcast_to(pred[..., None], (*pred.shape, m))
    lifted_cases = [c if ic else lift_to_coeff(c, m, _cfg.dtype)
                    for c, ic in zip(cases, case_is_c)]
    new_coeffs = lax.select_n_p.bind(pred_bc, *lifted_cases)
    return new_coeffs, True


if hasattr(lax, "select_n_p"):
    tp_registry[lax.select_n_p] = _handle_select_n


# --- split ---


def _handle_split(x, *, _is_coeff, _cfg, sizes, axis):
    if not _is_coeff[0]:
        return lax.split_p.bind(x, sizes=sizes, axis=axis), [False] * len(sizes)
    chunks = lax.split_p.bind(x, sizes=sizes, axis=axis)
    return chunks, [True] * len(chunks)


if hasattr(lax, "split_p"):
    tp_registry[lax.split_p] = _handle_split


# --- pjit (nested jit) ---


def _handle_pjit(*args, _is_coeff, _cfg, **bind_params):
    bind_jaxpr = bind_params.pop("jaxpr")
    if isinstance(bind_jaxpr, jax.extend.core.ClosedJaxpr):
        bind_jaxpr = bind_jaxpr.jaxpr

    # Reconstruct TPs for the recursive call
    tp_args = []
    for a, ic in zip(args, _is_coeff):
        if ic:
            tp_args.append(_wrap_tp(a, _cfg))
        else:
            tp_args.append(a)

    results = pjet_jaxpr(bind_jaxpr, [], *tp_args, max_order=_cfg.leaf_order)

    # Extract coefficients from result TPs
    out_vals = []
    out_flags = []
    for r in results:
        if is_tensor_polynomial(r):
            out_vals.append(r.coeffs)
            out_flags.append(True)
        else:
            out_vals.append(r)
            out_flags.append(False)

    if len(results) == 1:
        return out_vals[0], out_flags[0]
    return out_vals, out_flags


_jit_primitive = getattr(jax._src.pjit, "jit_p", getattr(jax._src.pjit, "pjit_p", None))
if _jit_primitive is not None:
    tp_registry[_jit_primitive] = _handle_pjit


# ---------------------------------------------------------------------------
# Arithmetic
# ---------------------------------------------------------------------------


def _add_coeff_scalar(coeffs, val, m):
    """Add a plain value to the constant term of a coefficient array."""
    val = jnp.asarray(val)
    bc_shape = jnp.broadcast_shapes(coeffs.shape[:-1], val.shape)
    val_bc = jnp.broadcast_to(val, bc_shape)
    x_bc = jnp.broadcast_to(coeffs, (*bc_shape, m))
    const_col = x_bc[..., 0:1] + val_bc[..., None]
    return jnp.concatenate([const_col, x_bc[..., 1:]], axis=-1)


def _handle_add(x, y, *, _is_coeff, _cfg):
    xc, yc = _is_coeff
    if xc and yc:
        return x + y, True
    elif xc:
        return _add_coeff_scalar(x, y, _cfg.num_monomials), True
    elif yc:
        return _add_coeff_scalar(y, x, _cfg.num_monomials), True
    return lax.add(x, y), False


tp_registry[lax.add_p] = _handle_add
tp_registry[ad_util.add_any_p] = _handle_add


def _handle_neg(x, *, _is_coeff, _cfg):
    if _is_coeff[0]:
        return -x, True
    return lax.neg(x), False


tp_registry[lax.neg_p] = _handle_neg


def _handle_sub(x, y, *, _is_coeff, _cfg):
    xc, yc = _is_coeff
    if xc and yc:
        return x - y, True
    elif xc:
        return _add_coeff_scalar(x, -jnp.asarray(y), _cfg.num_monomials), True
    elif yc:
        return _add_coeff_scalar(-y, jnp.asarray(x), _cfg.num_monomials), True
    return lax.sub(x, y), False


tp_registry[lax.sub_p] = _handle_sub


def _mul_coeff_coeff(x, y, cfg):
    """Multiply two coefficient arrays, dispatching sparse paths."""
    from taylax.unmixed import UnmixedTensorPolynomial, unmixed_mul_coeffs
    if cfg.cls is UnmixedTensorPolynomial and cfg.uniform_order:
        return unmixed_mul_coeffs(x, y, cfg.d, cfg.max_order)
    return sparse_mul_coeffs(
        x, y, cfg.sparse_left_idx, cfg.sparse_right_idx,
        cfg.sparse_target_idx, cfg.num_monomials,
    )


def _handle_mul(x, y, *, _is_coeff, _cfg):
    xc, yc = _is_coeff
    if xc and yc:
        return _mul_coeff_coeff(x, y, _cfg), True
    elif xc:
        return x * jnp.asarray(y)[..., None], True
    elif yc:
        return y * jnp.asarray(x)[..., None], True
    return lax.mul(x, y), False


tp_registry[lax.mul_p] = _handle_mul


def _handle_integer_pow(x, y: int, *, _is_coeff, _cfg):
    if not _is_coeff[0]:
        return lax.integer_pow(x, y), False
    if y == 0:
        return lift_to_coeff(
            jnp.ones(x.shape[:-1], dtype=x.dtype), _cfg.num_monomials
        ), True
    if y < 0:
        raise ValueError("Negative integer powers not supported for TensorPolynomial")
    result = x
    for _ in range(y - 1):
        result = _mul_coeff_coeff(result, x, _cfg)
    return result, True


tp_registry[lax.integer_pow_p] = _handle_integer_pow

if hasattr(lax, "square_p"):
    def _handle_square(x, *, _is_coeff, _cfg):
        return _handle_integer_pow(x, 2, _is_coeff=_is_coeff, _cfg=_cfg)
    tp_registry[lax.square_p] = _handle_square


# ---------------------------------------------------------------------------
# Dot general
# ---------------------------------------------------------------------------


def _handle_dot_general(A, B, *, _is_coeff, _cfg, **kwargs):
    dimension_numbers = kwargs["dimension_numbers"]
    (lhs_c, rhs_c), (lhs_b, rhs_b) = dimension_numbers
    ac, bc = _is_coeff

    if not ac and bc:
        # Array × Coeff: linear operation on coefficients
        result = lax.dot_general(jnp.asarray(A), B, dimension_numbers=dimension_numbers)
        return result, True

    if ac and not bc:
        # Coeff × Array: swap, compute, transpose back
        B_arr = jnp.asarray(B)
        swapped_dims = ((rhs_c, lhs_c), (rhs_b, lhs_b))
        result = lax.dot_general(B_arr, A, dimension_numbers=swapped_dims)

        nb = len(lhs_b)
        n_rem_A = A.ndim - 1 - len(lhs_c) - len(lhs_b)  # -1 for monomial dim
        n_rem_B = B_arr.ndim - len(rhs_c) - len(rhs_b)

        if n_rem_A > 0 and n_rem_B > 0:
            perm = (
                *range(nb),
                *range(nb + n_rem_B, nb + n_rem_B + n_rem_A),
                *range(nb, nb + n_rem_B),
                nb + n_rem_A + n_rem_B,  # monomial dim stays last
            )
            result = jnp.transpose(result, perm)
        return result, True

    if ac and bc:
        # Coeff × Coeff: gather sparse pairs, dot, scatter
        m = _cfg.num_monomials
        left_idx = _cfg.sparse_left_idx
        right_idx = _cfg.sparse_right_idx
        target_idx = _cfg.sparse_target_idx

        # Gather left and right monomial slices: (..., num_valid)
        A_left = A[..., left_idx]    # (..., output_A_dims, num_valid)
        B_right = B[..., right_idx]  # (..., output_B_dims, num_valid)

        # For each valid pair, do dot_general on the non-monomial dims
        dot_fn = lambda a, b: lax.dot_general(a, b, dimension_numbers=dimension_numbers)
        vmap_dot = jax.vmap(dot_fn, (-1, -1), -1)
        products = vmap_dot(A_left, B_right)  # (..., result_dims, num_valid)

        result = jnp.zeros((*products.shape[:-1], m), dtype=A.dtype)
        result = result.at[..., target_idx].add(products)
        return result, True

    return lax.dot_general_p.bind(A, B, **kwargs), False


tp_registry[lax.dot_general_p] = _handle_dot_general


# ---------------------------------------------------------------------------
# Reductions
# ---------------------------------------------------------------------------


def _handle_reduce_sum(x, *, _is_coeff, _cfg, axes, **kwargs):
    if not _is_coeff[0]:
        return lax.reduce_sum_p.bind(x, axes=axes, **kwargs), False
    return jnp.sum(x, axis=axes), True


tp_registry[lax.reduce_sum_p] = _handle_reduce_sum


def _handle_reduce_max(x, *, _is_coeff, _cfg, axes, **kwargs):
    if not _is_coeff[0]:
        return lax.reduce_max_p.bind(x, axes=axes, **kwargs), False
    val = x[..., 0]  # constant term = f(center)
    result = jnp.max(val, axis=axes)
    return lift_to_coeff(result, _cfg.num_monomials, _cfg.dtype), True


tp_registry[lax.reduce_max_p] = _handle_reduce_max


def _handle_reduce_min(x, *, _is_coeff, _cfg, axes, **kwargs):
    if not _is_coeff[0]:
        return lax.reduce_min_p.bind(x, axes=axes, **kwargs), False
    val = x[..., 0]
    result = jnp.min(val, axis=axes)
    return lift_to_coeff(result, _cfg.num_monomials, _cfg.dtype), True


tp_registry[lax.reduce_min_p] = _handle_reduce_min


# ---------------------------------------------------------------------------
# Univariate functions — compose_univariate via raw coefficient functions
# ---------------------------------------------------------------------------


def _register_univariate(primitive: Primitive, func: Callable) -> None:
    """Register a JAX primitive as a univariate function for TP composition."""
    _univariate_prim_to_func[primitive] = func

    def _handler(x, *, _is_coeff, _cfg, accuracy=None):
        if not _is_coeff[0]:
            return primitive.bind(x), False

        # Dispatch to the right compose function based on TP subclass
        from taylax.unmixed import UnmixedTensorPolynomial, unmixed_compose_coeffs
        from taylax.full import FullTensorPolynomial, full_compose_coeffs

        if _cfg.cls is UnmixedTensorPolynomial:
            result = unmixed_compose_coeffs(
                x, func, _cfg.d, _cfg.max_order, _cfg.leaf_shapes, _cfg.leaf_order,
            )
        else:
            result = full_compose_coeffs(
                x, func, _cfg.max_order,
                _cfg.sparse_left_idx, _cfg.sparse_right_idx,
                _cfg.sparse_target_idx, _cfg.num_monomials,
            )
        return result, True

    tp_registry[primitive] = _handler


_register_univariate(lax.exp_p, jnp.exp)
_register_univariate(lax.log_p, jnp.log)
_register_univariate(lax.log1p_p, jnp.log1p)
_register_univariate(lax.sin_p, jnp.sin)
_register_univariate(lax.cos_p, jnp.cos)
_register_univariate(lax.tan_p, jnp.tan)
_register_univariate(lax.tanh_p, jnp.tanh)
_register_univariate(lax.sqrt_p, jnp.sqrt)
_register_univariate(lax.asin_p, jnp.arcsin)
_register_univariate(lax.atan_p, jnp.arctan)


# --- abs (non-smooth, center evaluation) ---


def _handle_abs(x, *, _is_coeff, _cfg):
    if not _is_coeff[0]:
        return jnp.abs(x), False
    pred = x[..., 0] >= 0  # sign at center
    pred_bc = pred[..., None]
    return jnp.where(pred_bc, x, -x), True


tp_registry[lax.abs_p] = _handle_abs


# --- div: x / y via reciprocal compose + mul ---


def _compose_recip(coeffs, cfg):
    """Compose with reciprocal function, dispatching by TP class."""
    from taylax.unmixed import UnmixedTensorPolynomial, unmixed_compose_coeffs
    from taylax.full import FullTensorPolynomial, full_compose_coeffs

    if cfg.cls is UnmixedTensorPolynomial:
        return unmixed_compose_coeffs(
            coeffs, _reciprocal_func, cfg.d, cfg.max_order,
            cfg.leaf_shapes, cfg.leaf_order,
        )
    else:
        return full_compose_coeffs(
            coeffs, _reciprocal_func, cfg.max_order,
            cfg.sparse_left_idx, cfg.sparse_right_idx,
            cfg.sparse_target_idx, cfg.num_monomials,
        )


def _handle_div(x, y, *, _is_coeff, _cfg):
    xc, yc = _is_coeff
    if yc:
        recip_y = _compose_recip(y, _cfg)
    else:
        recip_y = 1.0 / jnp.asarray(y)

    if xc and yc:
        return _mul_coeff_coeff(x, recip_y, _cfg), True
    elif xc:
        return x * jnp.asarray(recip_y)[..., None], True
    else:
        return recip_y * jnp.asarray(x)[..., None], True


tp_registry[lax.div_p] = _handle_div


# --- pow: x^y = exp(y * log(x)) ---


def _compose_log(coeffs, cfg):
    from taylax.unmixed import UnmixedTensorPolynomial, unmixed_compose_coeffs
    from taylax.full import FullTensorPolynomial, full_compose_coeffs

    if cfg.cls is UnmixedTensorPolynomial:
        return unmixed_compose_coeffs(
            coeffs, jnp.log, cfg.d, cfg.max_order, cfg.leaf_shapes, cfg.leaf_order,
        )
    else:
        return full_compose_coeffs(
            coeffs, jnp.log, cfg.max_order,
            cfg.sparse_left_idx, cfg.sparse_right_idx,
            cfg.sparse_target_idx, cfg.num_monomials,
        )


def _compose_exp(coeffs, cfg):
    from taylax.unmixed import UnmixedTensorPolynomial, unmixed_compose_coeffs
    from taylax.full import FullTensorPolynomial, full_compose_coeffs

    if cfg.cls is UnmixedTensorPolynomial:
        return unmixed_compose_coeffs(
            coeffs, jnp.exp, cfg.d, cfg.max_order, cfg.leaf_shapes, cfg.leaf_order,
        )
    else:
        return full_compose_coeffs(
            coeffs, jnp.exp, cfg.max_order,
            cfg.sparse_left_idx, cfg.sparse_right_idx,
            cfg.sparse_target_idx, cfg.num_monomials,
        )


def _handle_pow(x, y, *, _is_coeff, _cfg):
    xc, yc = _is_coeff

    if xc:
        log_x = _compose_log(x, _cfg)
    else:
        log_x = jnp.log(jnp.asarray(x))

    # y * log(x)
    if yc and isinstance(log_x, jnp.ndarray) and log_x.ndim > 0 and log_x.shape[-1] == _cfg.num_monomials:
        # coeff * coeff
        y_log_x = _mul_coeff_coeff(y, log_x, _cfg)
        is_coeff_yl = True
    elif yc:
        y_log_x = y * jnp.asarray(log_x)[..., None]
        is_coeff_yl = True
    elif xc:
        y_log_x = log_x * jnp.asarray(y)[..., None]
        is_coeff_yl = True
    else:
        y_log_x = jnp.asarray(y) * log_x
        is_coeff_yl = False

    if is_coeff_yl:
        return _compose_exp(y_log_x, _cfg), True
    return jnp.exp(y_log_x), False


tp_registry[lax.pow_p] = _handle_pow


# --- max / min (non-polynomial, center evaluation) ---


def _handle_max(x, y, *, _is_coeff, _cfg):
    xc, yc = _is_coeff
    if not xc and not yc:
        return lax.max(x, y), False

    m = _cfg.num_monomials
    x_val = x[..., 0] if xc else jnp.asarray(x)
    y_val = y[..., 0] if yc else jnp.asarray(y)
    pred_bc = (x_val >= y_val)[..., None]

    x_c = x if xc else lift_to_coeff(x, m, _cfg.dtype)
    y_c = y if yc else lift_to_coeff(y, m, _cfg.dtype)
    return jnp.where(pred_bc, x_c, y_c), True


tp_registry[lax.max_p] = _handle_max


def _handle_min(x, y, *, _is_coeff, _cfg):
    xc, yc = _is_coeff
    if not xc and not yc:
        return lax.min(x, y), False

    m = _cfg.num_monomials
    x_val = x[..., 0] if xc else jnp.asarray(x)
    y_val = y[..., 0] if yc else jnp.asarray(y)
    pred_bc = (x_val <= y_val)[..., None]

    x_c = x if xc else lift_to_coeff(x, m, _cfg.dtype)
    y_c = y if yc else lift_to_coeff(y, m, _cfg.dtype)
    return jnp.where(pred_bc, x_c, y_c), True


tp_registry[lax.min_p] = _handle_min


# --- Reciprocal ---


def _handle_reciprocal(x, *, _is_coeff, _cfg):
    if not _is_coeff[0]:
        return 1.0 / x, False
    return _compose_recip(x, _cfg), True


if hasattr(lax, "reciprocal_p"):
    tp_registry[lax.reciprocal_p] = _handle_reciprocal
