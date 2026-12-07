# Analysis

Conditioning and identifiability diagnostics for identified parameters (`pinnrl.analysis`). Two questions are kept apart: how well the data determine the parameters (sensitivities, Fisher information, the Cramér–Rao bound; exact from a closed form or from the trained surrogate by the implicit-function theorem) and how well-conditioned training is (loss-Hessian and tangent-kernel spectra).

## The error of the solution

`error_map` measures the error of a trained network without the exact solution: a coarse finite-difference solve of the equation linearized about the network ([Training](../training.md#measuring-the-error-without-the-exact-solution)).

::: analysis.error_map.error_map

::: analysis.error_map.ErrorMap

`error_fit` solves the same equation by least squares in a basis of random features: no grid, any number of space dimensions. Its checks are the share of the rows it leaves and the share of the measured error that hangs on the weakest directions of the solve; for a network with a front it adds features that take the network's output.

::: analysis.error_fit.error_fit

::: analysis.error_fit.ErrorFit

## Identified parameters

::: analysis.sensitivity.exact_sensitivities

::: analysis.sensitivity.fisher_information

::: analysis.sensitivity.closed_form_bound

::: analysis.sensitivity.FisherSummary

::: analysis.surrogate.surrogate_sensitivities

::: analysis.surrogate.SurrogateSensitivity

::: analysis.spectrum.loss_hessian_spectrum

::: analysis.spectrum.HessianSpectrum

::: analysis.spectrum.tangent_kernel_spectrum

::: analysis.spectrum.KernelSpectrum

::: analysis.disturbance.perturb_observations

::: analysis.disturbance.linear_response

::: analysis.disturbance.stability_ratio

::: analysis.disturbance.StabilityRatio

::: analysis.disturbance.field_response

::: analysis.design.posterior_covariance

::: analysis.design.information

::: analysis.design.target_std

::: analysis.design.information_gain

::: analysis.design.greedy_design

::: analysis.design.DesignResult
