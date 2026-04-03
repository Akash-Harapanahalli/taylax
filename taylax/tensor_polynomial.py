"""Abstract TensorPolynomial base class.

A TensorPolynomial represents a polynomial function from arbitrary pytrees
to arbitrary pytrees, parameterized by its multiindex structure. Subclasses
define which multiindices are tracked and implement the Faa-di-Bruno
composition strategy appropriate for that structure.
"""

from abc import ABC, abstractmethod
from typing import Tuple

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike
import numpy as onp

from taylax.multiindex import MultiIndex, MultiIndexArray
from taylax.pytree_utils import (
    PyTreeShape,
    pack_pytree,
    normalize_leaf_order,
    leaf_slice,
    max_leaf_order,
    check_leaf_bounds,
    _multiindex_in_leaf_bounds,
    _is_array_leaf,
)


class TensorPolynomial(ABC):
    r"""Abstract base for multivariate polynomials centered at a point.

    .. math::
        p(x) = \sum_{\alpha \in \mathcal{A}} a_\alpha (x - x_0)^\alpha

    where :math:`\mathcal{A}` is the set of multiindices tracked by the
    subclass (e.g., all multiindices for FullTensorPolynomial, only unmixed
    for UnmixedTensorPolynomial).

    Parameters
    ----------
    coeffs : ArrayLike
        Polynomial coefficients, shape ``(*output_shape, num_monomials)``.
    multiindices : MultiIndexArray
        Tuple of MultiIndex objects, one per monomial.
    flat_center : ArrayLike
        Expansion point, shape ``(d,)``.
    """

    coeffs: Array
    multiindices: MultiIndexArray
    flat_center: Array

    def __init__(
        self,
        coeffs,
        multiindices,
        flat_center,
        *,
        input_pytree: "PyTreeShape | None" = None,
        output_pytree: "PyTreeShape | None" = None,
        leaf_order: "tuple[int, ...] | None" = None,
    ) -> None:
        self.coeffs = jnp.asarray(coeffs)
        self.multiindices = (
            multiindices
            if isinstance(multiindices, MultiIndexArray)
            else MultiIndexArray(multiindices)
        )
        self.flat_center = jnp.asarray(flat_center)
        self.input_pytree = input_pytree
        self.output_pytree = output_pytree
        self.leaf_order = leaf_order

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def _output_shape(self) -> "tuple[int, ...]":
        """Output shape, derived from coeffs. Last axis is monomial axis."""
        return self.coeffs.shape[:-1]

    @property
    def _domain_treedef(self):
        return self.input_pytree.treedef

    @property
    def _leaf_shapes(self):
        return self.input_pytree.leaf_shapes

    @property
    def center(self):
        """Structured center (PyTree of Arrays)."""
        return self.input_pytree.unflatten(self.flat_center)

    @property
    def n(self) -> int:
        """Output dimension (total number of scalar outputs)."""
        import math
        return math.prod(self._output_shape) if self._output_shape else 1

    @property
    def d(self) -> int:
        """Input dimension (number of scalar input variables)."""
        return self.multiindices.d

    @property
    def num_monomials(self) -> int:
        return self.coeffs.shape[-1]

    @property
    def order(self) -> "tuple[int, ...]":
        return self.leaf_order

    @property
    def max_order(self) -> int:
        """Maximum order across all leaves."""
        return max(self.leaf_order)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._output_shape

    @property
    def output_shape(self) -> Tuple[int, ...]:
        return self._output_shape

    @property
    def dtype(self) -> jnp.dtype:
        return self.coeffs.dtype

    @property
    def domain_treedef(self):
        return self.input_pytree.treedef

    @property
    def leaf_shapes(self):
        return self.input_pytree.leaf_shapes

    @property
    def constant_term(self) -> Array:
        """Constant (order-0) term, shape ``(*output_shape,)``.

        The constant multiindex (0,...,0) is always at index 0 in
        canonical orderings.
        """
        return self.coeffs[..., 0]

    # ------------------------------------------------------------------
    # JAX pytree protocol
    # ------------------------------------------------------------------

    def tree_flatten(self) -> Tuple[Tuple[Array, Array], tuple]:
        return (
            (self.coeffs, self.flat_center),
            (self.multiindices, self.input_pytree, self.output_pytree, self.leaf_order),
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children) -> "TensorPolynomial":
        coeffs, flat_center = children
        multiindices, input_pytree, output_pytree, leaf_order = aux_data
        obj = object.__new__(cls)
        obj.coeffs = coeffs
        obj.multiindices = multiindices
        obj.flat_center = flat_center
        obj.input_pytree = input_pytree
        obj.output_pytree = output_pytree
        obj.leaf_order = leaf_order
        return obj

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, x: ArrayLike, method: str = "vmap") -> Array:
        """Evaluate the polynomial at a point.

        Parameters
        ----------
        x : ArrayLike
            Point, shape ``(d,)``.
        method : str
            ``'horner'``, ``'vmap'`` (default), or ``'cumprod'``.

        Returns
        -------
        Array
            Polynomial value, shape ``(*output_shape,)``.
        """
        x = jnp.asarray(x)
        dx = x - self.flat_center

        if method == "horner":
            d = self.d
            K = self.max_order
            output_shape = self._output_shape
            base = K + 1

            exps_np = self.multiindices.to_numpy()
            if d > 0:
                strides = onp.array(
                    [base ** (d - 1 - i) for i in range(d)], dtype=onp.int64
                )
                flat_idx = strides @ exps_np
            else:
                flat_idx = onp.zeros(self.num_monomials, dtype=onp.int64)

            T_flat = jnp.zeros((*output_shape, base**d), dtype=self.dtype)
            T_flat = T_flat.at[..., flat_idx].add(self.coeffs)
            T = T_flat.reshape(*output_shape, *([base] * d))

            current = T
            for i in range(d - 1, -1, -1):
                result = current[..., K]
                for k in range(K - 1, -1, -1):
                    result = current[..., k] + dx[i] * result
                current = result

            return current
        elif method in ("vmap", "cumprod"):
            monomials = self.evaluate_monomials(dx, method=method)
            return jnp.sum(self.coeffs * monomials, axis=-1)
        else:
            raise ValueError(
                f"Unknown evaluation method {method!r}; "
                "expected 'horner', 'vmap', or 'cumprod'"
            )

    def evaluate_monomials(self, dx: ArrayLike, method: str = "vmap") -> Array:
        """Evaluate each monomial (x - center)^alpha at dx = x - center.

        Parameters
        ----------
        dx : ArrayLike
            Offset from expansion center, shape ``(d,)``.
        method : str
            ``'vmap'`` (default) or ``'cumprod'``.
        """
        dx = jnp.asarray(dx)
        if method == "vmap":
            d = self.d
            K = self.max_order
            exps = self.multiindices.to_jnp()

            if d == 0:
                return jnp.ones(self.num_monomials, dtype=dx.dtype)

            power_table = jnp.stack(
                [
                    jnp.stack([jax.lax.integer_pow(dx[i], k) for k in range(K + 1)])
                    for i in range(d)
                ]
            )  # (d, K+1)

            def eval_monomial(exp_col):
                return jnp.prod(power_table[jnp.arange(d), exp_col])

            return jax.vmap(eval_monomial, in_axes=1)(exps)
        elif method == "cumprod":
            m = self.num_monomials
            monomials = jnp.ones(m, dtype=dx.dtype)
            for i in range(self.d):
                exps_i = [int(mi[i]) for mi in self.multiindices]
                max_k = max(exps_i)
                if max_k == 0:
                    continue
                pows_pos = jnp.cumprod(jnp.full(max_k, dx[i]))
                pows = jnp.concatenate([jnp.ones(1, dtype=dx.dtype), pows_pos])
                monomials = monomials * jnp.stack([pows[e] for e in exps_i])
            return monomials
        else:
            raise ValueError(
                f"Unknown evaluate_monomials method {method!r}; "
                "expected 'vmap' or 'cumprod'"
            )

    def evaluate_structured(self, *args):
        """Evaluate with structured domain (pytree arguments)."""
        treedef, leaf_shapes, flat_x = pack_pytree(args)
        if treedef != self._domain_treedef or leaf_shapes != self._leaf_shapes:
            raise ValueError(
                "Domain pytree structure must match the polynomial's domain structure, "
                f"got {treedef} and {leaf_shapes} instead of "
                f"{self._domain_treedef} and {self._leaf_shapes}."
            )
        return self.evaluate(flat_x)

    def __call__(self, *args):
        return self.evaluate_structured(*args)

    # ------------------------------------------------------------------
    # Order selection
    # ------------------------------------------------------------------

    def get_order(self, order: "int | tuple[int, ...]") -> "TensorPolynomial":
        """Extract terms of exactly the specified order."""
        leaf_order = normalize_leaf_order(
            order, self._domain_treedef, self._leaf_shapes
        )
        prev_leaf_order = tuple(o - 1 for o in leaf_order)
        keep_list = [
            _multiindex_in_leaf_bounds(mi, self._leaf_shapes, leaf_order)
            and not _multiindex_in_leaf_bounds(mi, self._leaf_shapes, prev_leaf_order)
            for mi in self.multiindices
        ]
        keep_mask = onp.array(keep_list)
        new_multiindices = MultiIndexArray(
            mi for mi, k in zip(self.multiindices, keep_list) if k
        )
        return self.__class__(
            self.coeffs[..., keep_mask],
            new_multiindices,
            self.flat_center,
            input_pytree=self.input_pytree,
            output_pytree=self.output_pytree,
            leaf_order=leaf_order,
        )

    def get_to_order(self, order: "int | tuple[int, ...]") -> "TensorPolynomial":
        """Extract terms up to and including the specified order."""
        leaf_order = normalize_leaf_order(
            order, self._domain_treedef, self._leaf_shapes
        )
        keep_list = [
            _multiindex_in_leaf_bounds(mi, self._leaf_shapes, leaf_order)
            for mi in self.multiindices
        ]
        keep_mask = onp.array(keep_list)
        new_multiindices = MultiIndexArray(
            mi for mi, k in zip(self.multiindices, keep_list) if k
        )
        return self.__class__(
            self.coeffs[..., keep_mask],
            new_multiindices,
            self.flat_center,
            input_pytree=self.input_pytree,
            output_pytree=self.output_pytree,
            leaf_order=leaf_order,
        )

    def reduce_order(self, target_order: "int | tuple[int, ...]") -> "TensorPolynomial":
        """Reduce order, zeroing high-order terms."""
        num_leaves = len(self._leaf_shapes)
        if isinstance(target_order, int):
            target_order = tuple([target_order] * num_leaves)
        else:
            target_order = tuple(target_order)

        keep_mask = check_leaf_bounds(
            self.multiindices, self._leaf_shapes, target_order
        )
        new_coeffs = jnp.where(keep_mask, self.coeffs, 0.0)

        return self.__class__(
            new_coeffs,
            self.multiindices,
            self.flat_center,
            input_pytree=self.input_pytree,
            output_pytree=self.output_pytree,
            leaf_order=target_order,
        )

    # ------------------------------------------------------------------
    # Concrete arithmetic (shared)
    # ------------------------------------------------------------------

    def add(self, other) -> "TensorPolynomial":
        """Add another TensorPolynomial or scalar.

        For TensorPolynomial + TensorPolynomial, multiindices must match
        exactly (no implicit canonicalization). Subclasses that need to
        reconcile different multiindex structures should override this.
        """
        if isinstance(other, TensorPolynomial):
            if self.multiindices != other.multiindices:
                raise ValueError(
                    "Cannot add TensorPolynomials with different multiindices. "
                    f"self has {self.num_monomials} monomials, "
                    f"other has {other.num_monomials} monomials."
                )
            broadcast_shape = jnp.broadcast_shapes(
                self._output_shape, other._output_shape
            )
            new_coeffs = (
                jnp.broadcast_to(self.coeffs, (*broadcast_shape, self.num_monomials))
                + jnp.broadcast_to(other.coeffs, (*broadcast_shape, other.num_monomials))
            )
            leaf_order = max_leaf_order(self.leaf_order, other.leaf_order)
            return self.__class__(
                new_coeffs,
                self.multiindices,
                self.flat_center,
                input_pytree=self.input_pytree,
                output_pytree=PyTreeShape.flat(broadcast_shape),
                leaf_order=leaf_order,
            )
        else:
            val = jnp.asarray(other)
            broadcast_shape = jnp.broadcast_shapes(self._output_shape, val.shape)
            val_broadcast = jnp.broadcast_to(val, broadcast_shape)
            x_coeffs = jnp.broadcast_to(
                self.coeffs, (*broadcast_shape, self.num_monomials)
            )
            # The constant multiindex (0,...,0) is always at index 0 in
            # canonical orderings. Add val only to that column via
            # slice + concatenate (no gather/scatter or conditional).
            const_col = x_coeffs[..., 0:1] + val_broadcast[..., None]
            new_coeffs = jnp.concatenate(
                [const_col, x_coeffs[..., 1:]], axis=-1
            )
            return self.__class__(
                new_coeffs,
                self.multiindices,
                self.flat_center,
                input_pytree=self.input_pytree,
                output_pytree=PyTreeShape.flat(broadcast_shape),
                leaf_order=self.leaf_order,
            )

    def neg(self) -> "TensorPolynomial":
        """Negate the polynomial."""
        return self.__class__(
            -self.coeffs,
            self.multiindices,
            self.flat_center,
            input_pytree=self.input_pytree,
            output_pytree=self.output_pytree,
            leaf_order=self.leaf_order,
        )

    def sub(self, other) -> "TensorPolynomial":
        """Subtract another TensorPolynomial or scalar."""
        if isinstance(other, TensorPolynomial):
            return self.add(other.neg())
        return self.add(-jnp.asarray(other))

    def scalar_mul(self, scalar) -> "TensorPolynomial":
        """Multiply by a scalar (not a TensorPolynomial)."""
        alpha = jnp.asarray(scalar)
        broadcast_shape = jnp.broadcast_shapes(self._output_shape, alpha.shape)
        alpha_bc = jnp.broadcast_to(alpha, broadcast_shape)
        x_coeffs = jnp.broadcast_to(self.coeffs, (*broadcast_shape, self.num_monomials))
        new_coeffs = alpha_bc[..., None] * x_coeffs
        return self.__class__(
            new_coeffs,
            self.multiindices,
            self.flat_center,
            input_pytree=self.input_pytree,
            output_pytree=PyTreeShape.flat(broadcast_shape),
            leaf_order=self.leaf_order,
        )

    # ------------------------------------------------------------------
    # Abstract methods (Faa-di-Bruno)
    # ------------------------------------------------------------------

    @abstractmethod
    def mul(self, other: "TensorPolynomial", max_order=None) -> "TensorPolynomial":
        """Polynomial × polynomial multiplication.

        Each subclass implements the Faa-di-Bruno product strategy
        appropriate for its multiindex structure.
        """
        ...

    @abstractmethod
    def to_canonical(self, target_order=None) -> "TensorPolynomial":
        """Canonicalize to this subclass's expected multiindex structure.

        Scatter current coefficients into the canonical multiindex set
        for this polynomial type and order.
        """
        ...

    @abstractmethod
    def compose_univariate(self, func, max_order=None) -> "TensorPolynomial":
        """Compute g(p(x)) for scalar function g.

        Each subclass implements the Faa-di-Bruno composition strategy
        appropriate for its multiindex structure, using Taylor coefficients
        from taylax.univariate.
        """
        ...

    # ------------------------------------------------------------------
    # Dunder arithmetic
    # ------------------------------------------------------------------

    def __add__(self, other):
        return self.add(other)

    def __radd__(self, other):
        return self.add(other)

    def __sub__(self, other):
        return self.sub(other)

    def __rsub__(self, other):
        return self.neg().add(other)

    def __neg__(self):
        return self.neg()

    def __mul__(self, other):
        if isinstance(other, TensorPolynomial):
            return self.mul(other)
        return self.scalar_mul(other)

    def __rmul__(self, other):
        if isinstance(other, TensorPolynomial):
            return other.mul(self)
        return self.scalar_mul(other)

    def __matmul__(self, other):
        from taylax.pjet import pjet
        return pjet(jnp.matmul)(self, other)

    def __rmatmul__(self, other):
        from taylax.pjet import pjet
        return pjet(jnp.matmul)(other, self)

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def __getitem__(self, idx) -> "TensorPolynomial":
        c = self.coeffs[idx]
        if c.ndim == 0:
            raise ValueError("Cannot index into monomial dimension directly")
        return self.__class__(
            c,
            self.multiindices,
            self.flat_center,
            input_pytree=self.input_pytree,
            output_pytree=PyTreeShape.flat(c.shape[:-1]),
            leaf_order=self.leaf_order,
        )

    def __len__(self) -> int:
        if len(self._output_shape) == 0:
            raise TypeError("Scalar TensorPolynomial has no len()")
        return self._output_shape[0]

    # ------------------------------------------------------------------
    # String representation
    # ------------------------------------------------------------------

    def __str__(self) -> str:
        cls_name = self.__class__.__name__
        in_shapes = (
            self.input_pytree.leaf_shapes if self.input_pytree is not None else None
        )
        out_shapes = (
            self.output_pytree.leaf_shapes
            if self.output_pytree is not None
            else (self._output_shape,)
        )
        in_str = (
            in_shapes[0] if in_shapes is not None and len(in_shapes) == 1 else in_shapes
        )
        out_str = (
            out_shapes[0]
            if out_shapes is not None and len(out_shapes) == 1
            else out_shapes
        )
        return (
            f"{cls_name}(input_shape={in_str}, output_shape={out_str}, "
            f"order={self.order}, monomials={self.num_monomials})"
        )

    def __repr__(self) -> str:
        cls_name = self.__class__.__name__
        return (
            f"{cls_name}(coeffs={self.coeffs!r}, multiindices={self.multiindices!r}, "
            f"flat_center={self.flat_center!r})"
        )

    # ------------------------------------------------------------------
    # Class methods (factories)
    # ------------------------------------------------------------------

    @classmethod
    def _canonical_multiindices(
        cls,
        leaf_shapes: "tuple[tuple[int, ...], ...]",
        leaf_order: "tuple[int, ...]",
    ) -> MultiIndexArray:
        """Return the canonical multiindex set for this subclass.

        Subclasses override to define their multiindex structure.
        Default uses the full total-degree set.
        """
        return leaf_total_degree_exponents(leaf_shapes, leaf_order)

    @classmethod
    def constant(
        cls,
        val: ArrayLike,
        flat_center: ArrayLike,
        input_pytree: PyTreeShape,
        leaf_order: "tuple[int, ...]",
        output_pytree: "PyTreeShape | None" = None,
    ) -> "TensorPolynomial":
        """Create a constant polynomial."""
        val = jnp.asarray(val)
        output_shape = val.shape
        _leaf_shapes = input_pytree.leaf_shapes

        multiindices = cls._canonical_multiindices(_leaf_shapes, leaf_order)

        coeffs = jnp.zeros((*output_shape, multiindices.num_monomials), dtype=val.dtype)
        coeffs = coeffs.at[..., 0].set(val)

        if output_pytree is None:
            output_pytree = PyTreeShape.flat(output_shape)

        return cls(
            coeffs,
            multiindices,
            flat_center,
            input_pytree=input_pytree,
            output_pytree=output_pytree,
            leaf_order=leaf_order,
        )

    @classmethod
    def identity(
        cls,
        center: "ArrayLike",
        order: "int | object" = 1,
    ) -> "TensorPolynomial":
        """Create a polynomial representing the identity function.

        The polynomial is p(x) = x, expanded around center.

        Parameters
        ----------
        center : ArrayLike or PyTree[ArrayLike]
            Expansion point.
        order : int or PyTree[int]
            Polynomial degree bounds.

        Returns
        -------
        TensorPolynomial
            Identity polynomial satisfying p(center) == center.
        """
        center = jnp.asarray(center)
        treedef, leaf_shapes, flat_center = pack_pytree(center)
        leaf_order = normalize_leaf_order(order, treedef, leaf_shapes)
        total_dim = flat_center.shape[0]

        multiindices = cls._canonical_multiindices(leaf_shapes, leaf_order)
        exponents = multiindices.to_jnp()  # (d, m)

        is_constant = jnp.sum(exponents, axis=0) == 0  # (m,)

        eye_n = jnp.eye(total_dim, dtype=jnp.int32)  # (d, d)
        is_linear = jnp.all(exponents[:, None, :] == eye_n[:, :, None], axis=0)  # (d, m)

        coeffs = jnp.where(is_constant[None, :], flat_center[:, None], 0.0) + jnp.where(
            is_linear, 1.0, 0.0
        )  # (d, m)

        input_pytree = PyTreeShape(treedef, leaf_shapes)
        output_pytree = PyTreeShape(treedef, leaf_shapes)

        return cls(
            coeffs,
            multiindices,
            flat_center,
            input_pytree=input_pytree,
            output_pytree=output_pytree,
            leaf_order=leaf_order,
        )


# ---------------------------------------------------------------------------
# Module-level functions
# ---------------------------------------------------------------------------

# Import here to avoid circular import at module level
from taylax.pytree_utils import leaf_total_degree_exponents


def tensor_polynomial_concatenate(
    tps: "list[TensorPolynomial]", axis: int = 0
) -> "TensorPolynomial":
    """Concatenate multiple TensorPolynomials along an output dimension.

    All input TensorPolynomials must share the same domain.

    Parameters
    ----------
    tps : list of TensorPolynomial
        TensorPolynomials to concatenate.
    axis : int
        Axis in the output shape along which to concatenate (default: 0).

    Returns
    -------
    TensorPolynomial
        Concatenated polynomial.
    """
    if len(tps) == 0:
        raise ValueError("Cannot concatenate empty list")

    if len(tps) == 1:
        return tps[0]

    ref = tps[0]
    from functools import reduce

    leaf_order = reduce(
        lambda a, b: tuple(max(ai, bi) for ai, bi in zip(a, b)),
        (tp.leaf_order for tp in tps),
    )

    # Shift negative axis to avoid hitting the monomial dimension (last axis)
    if axis < 0:
        axis -= 1
    coeffs = jnp.concatenate([tp.coeffs for tp in tps], axis=axis)

    merged_leaf_shapes = []
    for tp in tps:
        merged_leaf_shapes.extend(tp.output_pytree.leaf_shapes)
    merged_leaf_shapes = tuple(merged_leaf_shapes)
    dummy_leaves = [jnp.zeros(s) for s in merged_leaf_shapes]
    merged_treedef = jax.tree_util.tree_structure(
        dummy_leaves, is_leaf=_is_array_leaf
    )
    output_pytree = PyTreeShape(merged_treedef, merged_leaf_shapes)

    return type(ref)(
        coeffs,
        ref.multiindices,
        ref.flat_center,
        input_pytree=ref.input_pytree,
        output_pytree=output_pytree,
        leaf_order=leaf_order,
    )
