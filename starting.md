# Plan for `taylax`:

Taylax will be a library for Taylor-mode automatic differentiation using JAX in Python.

- jax.experimental.jet provides a high-order autodiff engine for single directions using the Faa-di-Bruno formula.
- We will implement an abstract `TensorPolynomial` class that represents, generally, a polynomial function from arbitrary pytrees to arbitrary pytrees. It has a member called multiindices that represents the various multiindices contributing to the tensor.
- We will implement an interpreter that traces functions using JAX and expects to propagate `TensorPolynomial` objects as jet propagation. This will allow us to extract the Taylor expansion of a fucntion at a point. The interface for this interpreter is as a function transformation: pjet(f) returns a function that propagates TensorPolynomials.
- There will be one class called FullTensorPolynomial that represents the full Taylor expansion. This being, multiindices contains every multiindex of the order of the input of the function.
- There will be other classes representing more sparse multiindices. For instance, UnmixedTensorPolynomial will only contain multiindices that are unmixed (i.e. only one variable is differentiated at a time). This will be very useful for computing, e.g., the Laplacian, which will be an UnmixedTensorPolynomial or order 2.
- Each of these classes will have their own implementations of the various operations (Faa-di-Bruno, multiplication, etc.) that propagate the corresponding multiindices. For instance, FullTensorPolynomial will have an expensive full Faa-di-Bruno computation, while UnmixedTensorPolynomial will have a much cheaper Faa-di-Bruno computation that only considers unmixed multiindices. These implementations will go into a dictionary object statically owned by the subclass, so the interpreter can easily look up the correct implementation.
- Some default implementations like addition, subtraction, scalar multiplication, can be shared by all subclasses, since they don't require any special handling of the multiindices. These will be implemented in the base class and inherited by all subclasses.
- Everything should be tracable, autodiffable, JIT-compatible, vmap-compatible, etc.

There is preliminary work done, but I want to refactor the existing code, building from the ground up to keep only the functionality we need.

The first step will be understanding and beginning to refactor the current structures in old/. 
- I want to keep the core logic: MultiIndex, MultiIndexArray, PytreeShape, etc. These utilities will be useful for expressing a polynomial p from Pytrees to Pytrees directly as a canonical vector input - to vector output form. 
- taylor_polynomial.py is essentially an implementation of the FullTensorPolynomial, since the important operations assume the 'canonical' structure of the multiindices, which is simply the structure of a FullTensorPolynomial.
- pjet.py is the implementation of the interpreter, which will be mostly reusable, but I want to refactor it to use the new structure of the TensorPolynomial classes

