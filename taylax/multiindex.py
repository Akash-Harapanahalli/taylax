"""Multi-index data structures for multivariate polynomial representations.

A multi-index α = (α₁, ..., αₙ) represents an exponent vector for
the monomial x^α = x₁^α₁ · x₂^α₂ · ... · xₙ^αₙ.
"""

import math

import jax.numpy as jnp
import numpy as onp
from jaxtyping import Array


class MultiIndex(tuple):
    """Multi-index α = (α₁, ..., αₙ) with αᵢ ∈ ℕ₀.

    Stores the count vector so that standard multi-index notation applies:
      |α| = Σαᵢ,  α! = Π(αᵢ!),  x^α = Πxᵢ^αᵢ, etc.
    """

    def __new__(cls, *args):
        return super().__new__(cls, args)

    def __repr__(self):
        return f"MultiIndex{super().__repr__()}"

    # --- Component-wise arithmetic ---

    def __add__(self, other):
        if not isinstance(other, tuple):
            return NotImplemented
        return MultiIndex(*(a + b for a, b in zip(self, other)))

    def __sub__(self, other):
        if not isinstance(other, tuple):
            return NotImplemented
        return MultiIndex(*(a - b for a, b in zip(self, other)))

    # --- Component-wise ordering (overrides tuple's lexicographic order) ---

    def __le__(self, other):
        if not isinstance(other, tuple):
            return NotImplemented
        return all(a <= b for a, b in zip(self, other))

    def __lt__(self, other):
        if not isinstance(other, tuple):
            return NotImplemented
        return all(a < b for a, b in zip(self, other))

    def __ge__(self, other):
        if not isinstance(other, tuple):
            return NotImplemented
        return all(a >= b for a, b in zip(self, other))

    def __gt__(self, other):
        if not isinstance(other, tuple):
            return NotImplemented
        return all(a > b for a, b in zip(self, other))

    # --- Multi-index operations ---

    def __abs__(self):
        """Order of the multi-index: |α| = Σαᵢ."""
        return sum(self)

    def factorial(self):
        """α! = α₁! · α₂! · ... · αₙ!"""
        result = 1
        for a in self:
            result *= math.factorial(a)
        return result

    def inv_factorial(self):
        """1/α! = exp(-Σᵢ lgamma(αᵢ + 1)), numerically stable via log-gamma."""
        return math.exp(-sum(math.lgamma(a + 1) for a in self))

    def binomial(self, other):
        """Binomial coefficient C(α, β) = α! / (β! · (α−β)!), requires β ≤ α."""
        if not (other <= self):
            raise ValueError(f"β={other} must be ≤ α={self} component-wise")
        diff = self - other
        return self.factorial() // (other.factorial() * diff.factorial())

    def multinomial(self):
        """Multinomial coefficient: |α|! / α!"""
        return math.factorial(abs(self)) // self.factorial()

    def power(self, x):
        """x^α = x₁^α₁ · x₂^α₂ · ... · xₙ^αₙ, requires len(x) == len(α)."""
        if len(x) != len(self):
            raise ValueError(f"len(x)={len(x)} must equal len(α)={len(self)}")
        result = 1
        for xi, ai in zip(x, self):
            result = result * xi**ai
        return result


class MultiIndexArray(tuple):
    """Ordered collection of MultiIndex objects, one per monomial.

    Stores monomials as a tuple of MultiIndex objects, providing a hashable
    representation of the exponent structure.  Use :meth:`to_jnp` to obtain
    a ``(d, num_monomials)`` integer JAX array for numerical computation.

    Parameters
    ----------
    indices : iterable of MultiIndex, or array-like of shape (d, m)
        Either a sequence of MultiIndex objects (one per monomial) or a
        2-D integer array whose columns are the per-monomial exponent vectors.
    """

    def __new__(cls, indices):
        if hasattr(indices, "shape"):
            # numpy / jnp array of shape (d, m) — columns are exponent vectors
            d, m = indices.shape
            mis = tuple(
                MultiIndex(*[int(indices[i, j]) for i in range(d)]) for j in range(m)
            )
        else:
            mis = tuple(indices)
        return super().__new__(cls, mis)

    def __repr__(self):
        return f"MultiIndexArray({list(self)!r})"

    # --- Conversion ---

    def to_jnp(self) -> Array:
        """Return a jnp integer array of shape ``(d, num_monomials)``."""
        if len(self) == 0:
            return jnp.zeros((0, 0), dtype=jnp.int32)
        d = len(self[0])
        return jnp.array([[mi[i] for mi in self] for i in range(d)], dtype=jnp.int32)

    def to_numpy(self) -> "onp.ndarray":
        """Return a numpy integer array of shape ``(d, num_monomials)``."""
        if len(self) == 0:
            return onp.zeros((0, 0), dtype=onp.int32)
        d = len(self[0])
        return onp.array([[mi[i] for mi in self] for i in range(d)], dtype=onp.int32)

    # --- Convenience properties ---

    @property
    def d(self) -> int:
        """Number of variables (length of each MultiIndex)."""
        return len(self[0]) if self else 0

    @property
    def num_monomials(self) -> int:
        """Number of monomials stored."""
        return len(self)
