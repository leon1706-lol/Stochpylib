"""Native automatic differentiation: exact gradients, Jacobians and Hessians of functions
written with NumPy / ``scipy.special`` operations (forward-mode second-order jets).

Supported: elementwise ufuncs (exp/log/trig/hyperbolic/power, ``special.gammaln``, ``ndtr``,
``log_ndtr``, ``expit``, ...), reductions, indexing, ``concatenate``/``stack``/``where``/
``clip``/``sort``, ``dot``/``matmul``/``einsum``, and ``numpy.linalg`` ``solve``/``inv``/
``slogdet``/``det``/``cholesky``. Anything that would drop the derivative (``np.asarray``,
``float``, in-place assignment, an unsupported function) raises :class:`AutodiffError`.
``hessian`` falls back to differencing the exact gradient when a function uses an operation
with a first-order rule only (``cholesky``).
"""

from stochpylib._autodiff import (
    AutodiffError, grad, hessian, jacobian, value_and_grad,
)

__all__ = ["AutodiffError", "grad", "hessian", "jacobian", "value_and_grad"]
