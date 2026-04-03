"""Jaxpr interpreter for TensorPolynomial propagation.

Traces JAX functions and propagates TensorPolynomial objects through
the computation graph. Structural operations (reshape, transpose, etc.)
are handled by a global registry. Arithmetic and composition operations
delegate to methods on the TensorPolynomial subclass.
"""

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
    """Interpreter for Jaxpr with TensorPolynomial arguments."""

    def read(v: Atom) -> Any:
        return v.val if isinstance(v, Literal) else env[v]

    def write(v: Var, val: Any) -> None:
        if config.enable_checks.value and not config.dynamic_shapes.value:
            assert typecheck(v.aval, val), (v.aval, val)
        env[v] = val

    env: dict[Var, Any] = {}
    safe_map(write, jaxpr.constvars, consts)

    if output_pytree is not None:
        tp = args[0]
        sliced_args = []
        for i in range(output_pytree.num_leaves):
            slc = output_pytree.leaf_slice(i)
            sliced_args.append(tp[slc])
        safe_map(write, jaxpr.invars, sliced_args)
    else:
        safe_map(write, jaxpr.invars, args)
    lu = last_used(jaxpr)

    for eqn in jaxpr.eqns:
        bind_params = eqn.primitive.get_bind_params(eqn.params)
        name_stack = source_info_util.current_name_stack() + eqn.source_info.name_stack
        traceback = eqn.source_info.traceback if propagate_source_info else None

        with source_info_util.user_context(traceback, name_stack=name_stack):
            invars = safe_map(read, eqn.invars)
            if any(is_tensor_polynomial(read(iv)) for iv in eqn.invars):
                handler = _resolve_handler(eqn.primitive)
                if handler is None:
                    raise NotImplementedError(
                        f"{eqn.primitive} (name: {eqn.primitive.name}) "
                        f"not in tp_registry"
                    )
                if eqn.primitive in _needs_max_order:
                    ans = handler(*invars, max_order=max_order, **bind_params)
                else:
                    ans = handler(*invars, **bind_params)
            else:
                ans = eqn.primitive.bind(*invars, **bind_params)

        if eqn.primitive.multiple_results:
            safe_map(write, eqn.outvars, ans)
        else:
            write(eqn.outvars[0], ans)
        clean_up_dead_vars(eqn, env, lu)

    return safe_map(read, jaxpr.outvars)


def _resolve_handler(primitive: Primitive):
    """Look up handler by object identity, then by name as fallback."""
    handler = tp_registry.get(primitive)
    if handler is not None:
        return handler
    for prim, h in tp_registry.items():
        if prim.name == primitive.name:
            tp_registry[primitive] = h
            if prim in _needs_max_order:
                _needs_max_order.add(primitive)
            return h
    return None


# ---------------------------------------------------------------------------
# Passthrough / structural operations
# ---------------------------------------------------------------------------


def _make_tp_passthrough(primitive: Primitive):
    """Handler that applies the primitive to coefficients directly."""

    def _handler(*args, **kwargs):
        ref = None
        for a in jax.tree_util.tree_leaves(args, is_leaf=is_tensor_polynomial):
            if is_tensor_polynomial(a):
                ref = a
                break
        if ref is None:
            return primitive.bind(*args, **kwargs)

        getcoeffs = lambda x: x.coeffs if is_tensor_polynomial(x) else x
        args_coeffs = jax.tree_util.tree_map(
            getcoeffs, args, is_leaf=is_tensor_polynomial
        )
        new_coeffs = primitive.bind(*args_coeffs, **kwargs)

        return type(ref)(
            new_coeffs,
            ref.multiindices,
            ref.flat_center,
            input_pytree=ref.input_pytree,
            output_pytree=ref.output_pytree,
            leaf_order=ref.leaf_order,
        )

    tp_registry[primitive] = _handler


_make_tp_passthrough(lax.copy_p)
_make_tp_passthrough(lax.iota_p)
_make_tp_passthrough(lax.convert_element_type_p)
_make_tp_passthrough(debug_callback_p)


# --- Structural operations ---


def _make_tp_structural_p(primitive, adapt_coeff_kwargs):
    """Factory for structural operations that preserve polynomial structure."""

    def _tp_p(*args, **kwargs):
        ref_tp = None
        for arg in args:
            if is_tensor_polynomial(arg):
                ref_tp = arg
                break
        if ref_tp is None:
            return primitive.bind(*args, **kwargs)

        def _lift(arg):
            if is_tensor_polynomial(arg):
                return arg.coeffs
            if jnp.ndim(arg) < ref_tp.coeffs.ndim:
                m = ref_tp.num_monomials
                return jnp.concatenate(
                    [arg[..., None], jnp.zeros((*jnp.shape(arg), m - 1))], axis=-1
                )
            return arg

        coeff_kwargs = adapt_coeff_kwargs(kwargs, ref_tp)
        args_coeffs = [_lift(arg) for arg in args]
        new_coeffs = primitive.bind(*args_coeffs, **coeff_kwargs)

        return type(ref_tp)(
            new_coeffs,
            ref_tp.multiindices,
            ref_tp.flat_center,
            input_pytree=ref_tp.input_pytree,
            output_pytree=PyTreeShape.flat(new_coeffs.shape[:-1]),
            leaf_order=ref_tp.leaf_order,
        )

    tp_registry[primitive] = _tp_p


def _adapt_reshape(kwargs, tp):
    m = tp.num_monomials
    kw = {**kwargs, "new_sizes": (*kwargs["new_sizes"], m)}
    if kwargs.get("dimensions") is not None:
        kw["dimensions"] = (*kwargs["dimensions"], len(tp._output_shape))
    return kw


def _adapt_transpose(kwargs, tp):
    return {**kwargs, "permutation": (*kwargs["permutation"], len(tp._output_shape))}


def _adapt_squeeze(kwargs, tp):
    return kwargs


def _adapt_broadcast_in_dim(kwargs, tp):
    shape = kwargs["shape"]
    return {
        **kwargs,
        "shape": (*shape, tp.num_monomials),
        "broadcast_dimensions": (*kwargs["broadcast_dimensions"], len(shape)),
    }


def _adapt_slice(kwargs, tp):
    m = tp.num_monomials
    kw = {
        **kwargs,
        "start_indices": (*kwargs["start_indices"], 0),
        "limit_indices": (*kwargs["limit_indices"], m),
    }
    if kwargs.get("strides") is not None:
        kw["strides"] = (*kwargs["strides"], 1)
    return kw


def _adapt_concatenate(kwargs, tp):
    return kwargs


_make_tp_structural_p(lax.reshape_p, _adapt_reshape)
_make_tp_structural_p(lax.transpose_p, _adapt_transpose)
_make_tp_structural_p(lax.squeeze_p, _adapt_squeeze)
_make_tp_structural_p(lax.broadcast_in_dim_p, _adapt_broadcast_in_dim)
_make_tp_structural_p(lax.slice_p, _adapt_slice)
_make_tp_structural_p(lax.concatenate_p, _adapt_concatenate)


# --- Pad ---


def _tp_pad_p(operand, padding_value, *, padding_config):
    if not is_tensor_polynomial(operand) and not is_tensor_polynomial(padding_value):
        return lax.pad(operand, padding_value, padding_config)

    ref = operand if is_tensor_polynomial(operand) else padding_value
    m = ref.num_monomials

    if is_tensor_polynomial(operand):
        op_coeffs = operand.coeffs
    else:
        op_arr = jnp.asarray(operand)
        op_coeffs = (
            jnp.zeros((*op_arr.shape, m), dtype=op_arr.dtype).at[..., 0].set(op_arr)
        )

    if is_tensor_polynomial(padding_value):
        pv_coeffs = padding_value.coeffs
    else:
        pv_arr = jnp.asarray(padding_value)
        pv_coeffs = jnp.zeros(m, dtype=pv_arr.dtype).at[0].set(pv_arr)

    new_coeffs = jax.vmap(
        lax.pad, in_axes=(-1, 0, None), out_axes=-1
    )(op_coeffs, pv_coeffs, padding_config)

    return type(ref)(
        new_coeffs,
        ref.multiindices,
        ref.flat_center,
        input_pytree=ref.input_pytree,
        output_pytree=PyTreeShape.flat(new_coeffs.shape[:-1]),
        leaf_order=ref.leaf_order,
    )


tp_registry[lax.pad_p] = _tp_pad_p


# --- Dynamic slice ---


def _tp_dynamic_slice_p(x, *start_indices, slice_sizes):
    if not is_tensor_polynomial(x):
        return lax.dynamic_slice_p.bind(x, *start_indices, slice_sizes=slice_sizes)
    m = x.num_monomials
    new_coeffs = lax.dynamic_slice_p.bind(
        x.coeffs, *start_indices, 0, slice_sizes=(*slice_sizes, m)
    )
    return type(x)(
        new_coeffs,
        x.multiindices,
        x.flat_center,
        input_pytree=x.input_pytree,
        output_pytree=PyTreeShape.flat(new_coeffs.shape[:-1]),
        leaf_order=x.leaf_order,
    )


tp_registry[lax.dynamic_slice_p] = _tp_dynamic_slice_p


# --- Scatter operations ---


def _make_tp_scatter_p(primitive):
    """Factory for linear scatter operations (scatter, scatter_add)."""

    def _tp_p(operand, scatter_indices, updates, *, dimension_numbers, **kwargs):
        op_is_tp = is_tensor_polynomial(operand)
        upd_is_tp = is_tensor_polynomial(updates)
        if not op_is_tp and not upd_is_tp:
            return primitive.bind(
                operand, scatter_indices, updates,
                dimension_numbers=dimension_numbers, **kwargs,
            )

        ref_tp = operand if op_is_tp else updates
        m = ref_tp.num_monomials

        def _lift(arg):
            if is_tensor_polynomial(arg):
                return arg.coeffs
            return jnp.concatenate(
                [arg[..., None], jnp.zeros((*jnp.shape(arg), m - 1))], axis=-1
            )

        op_coeffs = _lift(operand)
        upd_coeffs = _lift(updates)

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

        return type(ref_tp)(
            new_coeffs,
            ref_tp.multiindices,
            ref_tp.flat_center,
            input_pytree=ref_tp.input_pytree,
            output_pytree=PyTreeShape.flat(new_coeffs.shape[:-1]),
            leaf_order=ref_tp.leaf_order,
        )

    tp_registry[primitive] = _tp_p


_make_tp_scatter_p(lax.scatter_p)
_make_tp_scatter_p(lax.scatter_add_p)


def _make_tp_scatter_nonlinear_p(primitive):
    """Factory for non-linear scatter ops (scatter_max, scatter_min)."""

    def _tp_p(operand, scatter_indices, updates, *, dimension_numbers, **kwargs):
        op_is_tp = is_tensor_polynomial(operand)
        upd_is_tp = is_tensor_polynomial(updates)
        if not op_is_tp and not upd_is_tp:
            return primitive.bind(
                operand, scatter_indices, updates,
                dimension_numbers=dimension_numbers, **kwargs,
            )

        ref_tp = operand if op_is_tp else updates
        op_val = (
            operand.evaluate(operand.flat_center) if op_is_tp else jnp.asarray(operand)
        )
        upd_val = (
            updates.evaluate(updates.flat_center) if upd_is_tp else jnp.asarray(updates)
        )

        result = primitive.bind(
            op_val, scatter_indices, upd_val,
            dimension_numbers=dimension_numbers, **kwargs,
        )

        return type(ref_tp).constant(
            result, ref_tp.flat_center, ref_tp.input_pytree, ref_tp.leaf_order,
        )

    tp_registry[primitive] = _tp_p


_make_tp_scatter_nonlinear_p(lax.scatter_max_p)
_make_tp_scatter_nonlinear_p(lax.scatter_min_p)


# --- select_n ---


def _tp_select_n_p(pred, *cases):
    if not any(is_tensor_polynomial(c) for c in cases):
        return lax.select_n_p.bind(pred, *cases)

    ref_tp = next(c for c in cases if is_tensor_polynomial(c))
    m = ref_tp.num_monomials

    def _lift(arg):
        if is_tensor_polynomial(arg):
            return arg.coeffs
        return jnp.concatenate(
            [arg[..., None], jnp.zeros((*jnp.shape(arg), m - 1))], axis=-1
        )

    pred_coeffs = jnp.broadcast_to(pred[..., None], (*pred.shape, m))
    cases_coeffs = [_lift(c) for c in cases]
    new_coeffs = lax.select_n_p.bind(pred_coeffs, *cases_coeffs)

    return type(ref_tp)(
        new_coeffs,
        ref_tp.multiindices,
        ref_tp.flat_center,
        input_pytree=ref_tp.input_pytree,
        output_pytree=PyTreeShape.flat(new_coeffs.shape[:-1]),
        leaf_order=ref_tp.leaf_order,
    )


if hasattr(lax, "select_n_p"):
    tp_registry[lax.select_n_p] = _tp_select_n_p


# --- split ---


def _tp_split_p(x, *, sizes, axis):
    if not is_tensor_polynomial(x):
        return lax.split_p.bind(x, sizes=sizes, axis=axis)

    coeff_chunks = lax.split_p.bind(x.coeffs, sizes=sizes, axis=axis)

    return [
        type(x)(
            c,
            x.multiindices,
            x.flat_center,
            input_pytree=x.input_pytree,
            output_pytree=PyTreeShape.flat(c.shape[:-1]),
            leaf_order=x.leaf_order,
        )
        for c in coeff_chunks
    ]


if hasattr(lax, "split_p"):
    tp_registry[lax.split_p] = _tp_split_p


# --- pjit ---


def _tp_pjit_p(*args, **bind_params):
    bind_jaxpr = bind_params.pop("jaxpr")
    if isinstance(bind_jaxpr, jax.extend.core.ClosedJaxpr):
        bind_jaxpr = bind_jaxpr.jaxpr
    eff_order = None
    for a in args:
        if is_tensor_polynomial(a):
            eff_order = (
                a.max_order if eff_order is None else max(eff_order, a.max_order)
            )

    if eff_order is None:
        eff_order = 2
    return pjet_jaxpr(bind_jaxpr, [], *args, max_order=eff_order)


_jit_primitive = getattr(jax._src.pjit, "jit_p", getattr(jax._src.pjit, "pjit_p", None))
if _jit_primitive is not None:
    tp_registry[_jit_primitive] = _tp_pjit_p


# ---------------------------------------------------------------------------
# Arithmetic — thin dispatchers to TensorPolynomial methods
# ---------------------------------------------------------------------------


def _handle_add(x, y):
    if is_tensor_polynomial(x):
        return x.add(y)
    elif is_tensor_polynomial(y):
        return y.add(x)
    return x + y


tp_registry[lax.add_p] = _handle_add
tp_registry[ad_util.add_any_p] = _handle_add


def _handle_neg(x):
    if is_tensor_polynomial(x):
        return x.neg()
    return -x


tp_registry[lax.neg_p] = _handle_neg


def _handle_sub(x, y):
    if is_tensor_polynomial(x):
        return x.sub(y)
    elif is_tensor_polynomial(y):
        return y.neg().add(x)
    return x - y


tp_registry[lax.sub_p] = _handle_sub


def _handle_mul(x, y, *, max_order=None):
    if is_tensor_polynomial(x) and is_tensor_polynomial(y):
        return x.mul(y, max_order=max_order)
    elif is_tensor_polynomial(x):
        return x.scalar_mul(y)
    elif is_tensor_polynomial(y):
        return y.scalar_mul(x)
    return x * y


tp_registry[lax.mul_p] = _handle_mul
_needs_max_order.add(lax.mul_p)


def _handle_integer_pow(x, y: int, *, max_order=None):
    if not is_tensor_polynomial(x):
        return lax.integer_pow(x, y)

    order = max_order if max_order is not None else x.max_order

    if y == 0:
        return type(x).constant(
            jnp.ones(x._output_shape, dtype=x.dtype),
            x.flat_center, x.input_pytree, x.leaf_order,
        )
    if y < 0:
        raise ValueError(
            "Negative integer powers not supported for TensorPolynomial"
        )
    result = x
    for _ in range(y - 1):
        result = result.mul(x, max_order=order)
    return result


tp_registry[lax.integer_pow_p] = _handle_integer_pow
_needs_max_order.add(lax.integer_pow_p)

if hasattr(lax, "square_p"):
    def _handle_square(x, *, max_order=None):
        return _handle_integer_pow(x, 2, max_order=max_order)
    tp_registry[lax.square_p] = _handle_square
    _needs_max_order.add(lax.square_p)


# ---------------------------------------------------------------------------
# Dot general
# ---------------------------------------------------------------------------


def _tp_dot_general_array(arr, tp, dim_nums):
    """Array @ TP: linear operation on coefficients."""
    new_coeffs = lax.dot_general(arr, tp.coeffs, dimension_numbers=dim_nums)
    return type(tp)(
        new_coeffs,
        tp.multiindices,
        tp.flat_center,
        input_pytree=tp.input_pytree,
        output_pytree=PyTreeShape.flat(new_coeffs.shape[:-1]),
        leaf_order=tp.leaf_order,
    )


def _handle_dot_general(A, B, *, max_order=None, **kwargs):
    dimension_numbers = kwargs["dimension_numbers"]
    (lhs_contracting, rhs_contracting), (lhs_batch, rhs_batch) = dimension_numbers

    if not is_tensor_polynomial(A) and is_tensor_polynomial(B):
        return _tp_dot_general_array(jnp.asarray(A), B, dimension_numbers)

    if is_tensor_polynomial(A) and not is_tensor_polynomial(B):
        B_arr = jnp.asarray(B)
        swapped_dims = ((rhs_contracting, lhs_contracting), (rhs_batch, lhs_batch))
        result = _tp_dot_general_array(B_arr, A, swapped_dims)

        nb = len(lhs_batch)
        n_rem_A = len(A._output_shape) - len(lhs_contracting) - len(lhs_batch)
        n_rem_B = B_arr.ndim - len(rhs_contracting) - len(rhs_batch)

        if n_rem_A > 0 and n_rem_B > 0:
            perm = (
                *range(nb),
                *range(nb + n_rem_B, nb + n_rem_B + n_rem_A),
                *range(nb, nb + n_rem_B),
                nb + n_rem_A + n_rem_B,
            )
            new_coeffs = jnp.transpose(result.coeffs, perm)
            return type(result)(
                new_coeffs,
                result.multiindices,
                result.flat_center,
                input_pytree=result.input_pytree,
                output_pytree=PyTreeShape.flat(new_coeffs.shape[:-1]),
                leaf_order=result.leaf_order,
            )
        return result

    if is_tensor_polynomial(A) and is_tensor_polynomial(B):
        if A.d != B.d:
            raise ValueError(f"Domain dimensions must match: {A.d} vs {B.d}")

        leaf_order = max_leaf_order(A.leaf_order, B.leaf_order)

        d = A.d
        m1 = A.num_monomials
        m2 = B.num_monomials

        product_mia = MultiIndexArray(
            (
                A.multiindices.to_numpy()[:, :, None]
                + B.multiindices.to_numpy()[:, None, :]
            ).reshape(d, m1 * m2)
        )

        contract_over_m2 = jax.vmap(
            lambda a, b: lax.dot_general(a, b, dimension_numbers=dimension_numbers),
            (None, -1), -1,
        )
        contract_over_m1m2 = jax.vmap(contract_over_m2, (-1, None), -1)
        result_coeffs_mm = contract_over_m1m2(A.coeffs, B.coeffs)
        result_coeffs = result_coeffs_mm.reshape(*result_coeffs_mm.shape[:-2], m1 * m2)

        keep_mask = check_leaf_bounds(product_mia, A._leaf_shapes, leaf_order)
        kept_coeffs = jnp.where(keep_mask, result_coeffs, 0.0)

        result = type(A)(
            kept_coeffs,
            product_mia,
            A.flat_center,
            input_pytree=A.input_pytree,
            output_pytree=PyTreeShape.flat(kept_coeffs.shape[:-1]),
            leaf_order=leaf_order,
        )
        return result.to_canonical(leaf_order)

    return lax.dot_general_p.bind(A, B, **kwargs)


tp_registry[lax.dot_general_p] = _handle_dot_general
_needs_max_order.add(lax.dot_general_p)


# ---------------------------------------------------------------------------
# Reductions
# ---------------------------------------------------------------------------


def _handle_reduce_sum(x, *, axes, **kwargs):
    if not is_tensor_polynomial(x):
        return lax.reduce_sum_p.bind(x, axes=axes, **kwargs)
    new_coeffs = jnp.sum(x.coeffs, axis=axes)
    return type(x)(
        new_coeffs,
        x.multiindices,
        x.flat_center,
        input_pytree=x.input_pytree,
        output_pytree=PyTreeShape.flat(new_coeffs.shape[:-1]),
        leaf_order=x.leaf_order,
    )


tp_registry[lax.reduce_sum_p] = _handle_reduce_sum


def _handle_reduce_max(x, *, axes, **kwargs):
    if not is_tensor_polynomial(x):
        return lax.reduce_max_p.bind(x, axes=axes, **kwargs)
    val = x.evaluate(x.flat_center)
    result = jnp.max(val, axis=axes)
    return type(x).constant(result, x.flat_center, x.input_pytree, x.leaf_order)


tp_registry[lax.reduce_max_p] = _handle_reduce_max


def _handle_reduce_min(x, *, axes, **kwargs):
    if not is_tensor_polynomial(x):
        return lax.reduce_min_p.bind(x, axes=axes, **kwargs)
    val = x.evaluate(x.flat_center)
    result = jnp.min(val, axis=axes)
    return type(x).constant(result, x.flat_center, x.input_pytree, x.leaf_order)


tp_registry[lax.reduce_min_p] = _handle_reduce_min


# ---------------------------------------------------------------------------
# Univariate functions — thin dispatchers to compose_univariate
# ---------------------------------------------------------------------------


def _register_univariate(primitive: Primitive, func: Callable) -> None:
    """Register a JAX primitive as a univariate function for TP composition."""
    _univariate_prim_to_func[primitive] = func

    def _handler(x, *, max_order=None, accuracy=None):
        if not is_tensor_polynomial(x):
            return primitive.bind(x)
        return x.compose_univariate(func, max_order=max_order)

    tp_registry[primitive] = _handler
    _needs_max_order.add(primitive)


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


def _handle_abs(x):
    if not is_tensor_polynomial(x):
        return jnp.abs(x)
    # Piecewise: inherit coefficients from the active branch at center
    pred = x.evaluate(x.flat_center) >= 0  # (*output_shape,)
    pred_bc = pred[..., None]  # broadcast over monomial dim
    new_coeffs = jnp.where(pred_bc, x.coeffs, -x.coeffs)
    return type(x)(
        new_coeffs,
        x.multiindices,
        x.flat_center,
        input_pytree=x.input_pytree,
        output_pytree=x.output_pytree,
        leaf_order=x.leaf_order,
    )


tp_registry[lax.abs_p] = _handle_abs


# --- div: x / y via reciprocal + mul ---


def _handle_div(x, y, *, max_order=None):
    recip_y = y.compose_univariate(_reciprocal_func, max_order=max_order) if is_tensor_polynomial(y) else 1.0 / jnp.asarray(y)
    if is_tensor_polynomial(x):
        if is_tensor_polynomial(recip_y):
            return x.mul(recip_y, max_order=max_order)
        else:
            return x.scalar_mul(recip_y)
    else:
        return recip_y.scalar_mul(jnp.asarray(x))


tp_registry[lax.div_p] = _handle_div
_needs_max_order.add(lax.div_p)


# --- pow: x^y = exp(y * log(x)) ---


def _handle_pow(x, y, *, max_order=None):
    order = max_order
    if order is None:
        order = None
        if is_tensor_polynomial(x):
            order = x.max_order
        if is_tensor_polynomial(y):
            order = y.max_order if order is None else max(order, y.max_order)
        if order is None:
            order = 2

    log_x = x.compose_univariate(jnp.log, max_order=order) if is_tensor_polynomial(x) else jnp.log(jnp.asarray(x))
    y_log_x = _handle_mul(y, log_x, max_order=order)
    if is_tensor_polynomial(y_log_x):
        return y_log_x.compose_univariate(jnp.exp, max_order=order)
    return jnp.exp(y_log_x)


tp_registry[lax.pow_p] = _handle_pow
_needs_max_order.add(lax.pow_p)


# --- max / min (non-polynomial, center evaluation) ---


def _handle_max(x, y):
    ref = x if is_tensor_polynomial(x) else y
    m = ref.num_monomials
    x_val = x.evaluate(x.flat_center) if is_tensor_polynomial(x) else jnp.asarray(x)
    y_val = y.evaluate(y.flat_center) if is_tensor_polynomial(y) else jnp.asarray(y)
    pred = x_val >= y_val  # (*output_shape,)
    pred_bc = pred[..., None]  # broadcast over monomial dim

    def _lift(arg):
        if is_tensor_polynomial(arg):
            return arg.coeffs
        a = jnp.asarray(arg)
        return jnp.zeros((*a.shape, m), dtype=a.dtype).at[..., 0].set(a)

    new_coeffs = jnp.where(pred_bc, _lift(x), _lift(y))
    return type(ref)(
        new_coeffs,
        ref.multiindices,
        ref.flat_center,
        input_pytree=ref.input_pytree,
        output_pytree=PyTreeShape.flat(new_coeffs.shape[:-1]),
        leaf_order=ref.leaf_order,
    )


tp_registry[lax.max_p] = _handle_max


def _handle_min(x, y):
    ref = x if is_tensor_polynomial(x) else y
    m = ref.num_monomials
    x_val = x.evaluate(x.flat_center) if is_tensor_polynomial(x) else jnp.asarray(x)
    y_val = y.evaluate(y.flat_center) if is_tensor_polynomial(y) else jnp.asarray(y)
    pred = x_val <= y_val  # (*output_shape,)
    pred_bc = pred[..., None]  # broadcast over monomial dim

    def _lift(arg):
        if is_tensor_polynomial(arg):
            return arg.coeffs
        a = jnp.asarray(arg)
        return jnp.zeros((*a.shape, m), dtype=a.dtype).at[..., 0].set(a)

    new_coeffs = jnp.where(pred_bc, _lift(x), _lift(y))
    return type(ref)(
        new_coeffs,
        ref.multiindices,
        ref.flat_center,
        input_pytree=ref.input_pytree,
        output_pytree=PyTreeShape.flat(new_coeffs.shape[:-1]),
        leaf_order=ref.leaf_order,
    )


tp_registry[lax.min_p] = _handle_min


# --- Reciprocal ---


def _handle_reciprocal(x, *, max_order=None):
    if not is_tensor_polynomial(x):
        return 1.0 / x
    one = type(x).constant(
        jnp.ones(x._output_shape, dtype=x.dtype),
        x.flat_center, x.input_pytree, x.leaf_order,
    )
    return _handle_div(one, x, max_order=max_order)
