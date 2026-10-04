# gaussian_processes/kernels/

The atomic kernels behind `GPRegression`, the sparse/classification engines and
`optimize_hyperparams`; composites (`KernelSum`, `KernelProduct`, ...) live in
`../kernel_ops.py`.

- `_base.py` — `BaseKernel` (call, `diag`, `get_params` / `set_params`), `StationaryKernel`,
  `NonStationaryKernel` and the `ConstantBasis` helper.
- `kernels.py` — `RBFKernel` (incl. ARD), `MaternKernel` (closed forms for nu in {0.5, 1.5, 2.5}),
  `PeriodicKernel`, `LinearKernel`, `PolynomialKernel`, `RationalQuadraticKernel`, `WhiteNoiseKernel`,
  `SpectralMixtureKernel`, `NeuralNetworkKernel`, `ArcCosineKernel`.

Hyperparameters are read and written through `get_params()` / `set_params()`; `ExactInference`
optimises them in log space with analytic gradients (`kernel_ops.kernel_grad` is the
finite-difference reference). Tests: `tests/gaussian_processes/tests.py`.
