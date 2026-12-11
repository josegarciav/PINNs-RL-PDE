# D12: the published numbers, with their sources

Collected on 2026-12-10 and 11 for [README.md](README.md). Relative L2 error unless stated.

- **How they were read**: through a tool that fetches the arXiv HTML page and summarizes it. Numbers marked (s) come from a search snippet and the page was not opened.
- **Before citing any of them in a paper, check it against the PDF.**

### Burgers, nu = 0.01/pi, [-1,1] x [0,1], u0 = -sin(pi x), u(+-1) = 0 (Raissi 2019)
| Source | Error | Network | Optimizer | Cost / hardware | Notes |
|---|---|---|---|---|---|
| Raissi et al. 2019, arXiv 1711.10561 (via ar5iv) | 6.7e-4 (best in their tables 4.9e-4) | 9 x 20 tanh, 3,021 weights | L-BFGS | about 60 s on one Titan X | N_u = 100, N_f = 10,000. https://ar5iv.labs.arxiv.org/html/1711.10561 |
| PINNacle, arXiv 2306.08827, Burgers1d-C | 1.33e-2 best (L-BFGS), 1.45e-2 vanilla | 5 x 100 | Adam 20k / L-BFGS | - | https://arxiv.org/html/2306.08827 |
| Urban, Stefanou, Pons, arXiv 2405.04230v3, Table 5 | (2.9 +- 0.4)e-6 | 3 x 20 tanh | Adam 5k + SSBroyden 5k | "standard PC or laptop" | hard IC/BC: u = -sin(pi x) + t (x^2 - 1) N; batch 10,000; ref Chebfun 2,000 modes. https://arxiv.org/html/2405.04230v3 |
| SOAP / gradient alignment, arXiv 2502.00604, Table 3 | 4.03e-5 (SOAP), 8.20e-5 (Adam) | PirateNet 3 blocks x 256 | SOAP, 1e5 steps, batch 8,192 | 4.05 h on one A6000 (Adam 1.18 h) | ref Chebfun, 200 x 512. https://arxiv.org/html/2502.00604 |
| Kiyani et al., arXiv 2501.16371v6, Table 1 | 1.62e-8 | 8 x 20 tanh, 3,021 weights | Adam 1k + SSBroyden (Wolfe) 30k | 2,812 s, RTX A6000, float64 | BC written as "periodic"; RAD resampling; 4 x 20 (1,341 weights): 7.57e-8 in 1,354 s; L-BFGS 2.05e-3. https://arxiv.org/html/2501.16371v6 |
| TINNs, arXiv 2601.20361v2, Table 2 | 6.89e-7 +- 3.97e-7 (TINN, 1,145 weights, LM); PirateNet+SOAP 1.97e-6; PINN 2.19e-4 | - | Levenberg-Marquardt | 0.75 h, one A6000 | mean of 5 runs. https://arxiv.org/html/2601.20361v2 |
| DSGNAR (Webb, Jerad, Cartis), arXiv 2607.02194, Table 1 | 7.97e-14 (float64), 4.75e-7 (float32) | SIREN 4 x 60, 11,285 weights (float64); 1,447 weights (float32) | sketched Gauss-Newton, 331 iterations | 346 s (float64), 9.8 s (float32), one H100 | DIFFERENT SETUP: their appendix C.1 gives nu = 0.01 (not 0.01/pi) and periodic sides built in by (cos pi x, sin pi x, t); 2^15 PDE + 2^14 initial points; one run, no seeds reported; they still set it against Kiyani's 1.62e-8. Not used as the bar for the Raissi setup. https://arxiv.org/html/2607.02194 |

### Allen-Cahn, u_t - 1e-4 u_xx + 5u^3 - 5u = 0, [-1,1] x [0,1], u0 = x^2 cos(pi x), periodic
| Source | Error | Network | Optimizer | Cost / hardware | Notes |
|---|---|---|---|---|---|
| Raissi's formulation (quoted in PirateNets Table 2) | 4.98e-1 | - | - | - | the plain PINN fails |
| jaxpi / expert's guide, arXiv 2308.08468 | 5.37e-5 | modified MLP 4 x 256, Fourier features, RWF | Adam, causal weights | 16 min (ablation run), GPU not named | https://arxiv.org/html/2308.08468 ; https://github.com/PredictiveIntelligenceLab/jaxpi |
| PirateNets, arXiv 2402.00326 | 2.24e-5 | PirateNet 3 blocks | Adam | - | Table 2 there also: causal 1.39e-4, RBA 4.55e-5. https://arxiv.org/html/2402.00326 |
| SOAP paper, arXiv 2502.00604 | 3.48e-6 | PirateNet 3 x 256 | SOAP 3e5 steps | 5.83 h on one A6000 | |
| Urban et al. 2405.04230v3 | (2.2 +- 0.7)e-6 | 3 x 30 tanh | Adam 5k + SSBroyden 15k | PC/laptop | periodic by Fourier features (exact), IC soft with weight 100; batch 10,000; ref Chebfun 512 modes |
| Kiyani et al. 2501.16371v6, Table 8 | 9.43e-7 | 3 x 30 tanh, 2,019 weights | Adam 5k + SSBroyden 30k | 2,000 s, float64 | the fetched text gives the IC as x^2 sin(2 pi x) (a different initial condition, or a typo), yet their Table 16 sets this number against SOAP's 3.48e-6 on the standard problem. Listed with that doubt. Their Table 16 also quotes SOAP on Burgers as 8.06e-6 and their own as 4.19e-8; single precision Burgers: 3.60e-5 (SSBroyden, 209 s) |
| TINNs 2601.20361v2 | 3.85e-6 (TINN) | 1,185 weights | LM | 0.78 h, A6000 | different IC: x^2 cos(3 pi x) + x^2. Not the same problem |
| AMStraMGRAM / ANaGRAM (s) | 5.87e-5 / 4.32e-3 "L2 error" | small | natural gradient | - | from a seminar slide in a search snippet; setup not confirmed |

### KdV, u_t + u u_x + 0.022^2 u_xxx = 0, [-1,1] x [0,1], u0 = cos(pi x), periodic
| Source | Error | Network | Cost |
|---|---|---|---|
| jaxpi (quoted in PirateNets) | 1.96e-3 | modified MLP | - |
| PirateNets 2402.00326 | 4.27e-4 | PirateNet 3 blocks | - |
| SOAP paper 2502.00604 | 3.40e-4 (Adam 7.04e-4) | PirateNet 3 x 256, 1e5 steps | 3.90 h, A6000 |
| TINNs 2601.20361v2 | 1.53e-4 +- 4.7e-5 | 1,185 weights, LM | 0.69 h, A6000 |
| DSGNAR 2607.02194 | 8.24e-11 (float64, 11,285 weights, 4 time intervals, 1,210 s H100); 9.55e-7 (float32, 5,121 weights, 275 s) | SIREN | H100 |
| Urban et al. (different KdV: two-soliton, alpha=1, beta=6, gamma=1) | (6 +- 0.7)e-6 | 3 x 30 | - |
NOT RUN in D12 (see below).

### Kuramoto-Sivashinsky (alpha = 100/16, beta = 100/16^2, gamma = 100/16^4, x in [0, 2 pi], u0 = cos x (1 + sin x))
| Source | Error | Notes |
|---|---|---|
| jaxpi | 1.61e-1 (t in [0,1]) | time marching |
| SOAP paper | 3.86e-2 (SOAP) / 3.51e-2 (Muon), T = 0.8 | 10 windows, 34 h on A6000 |
| Kiyani et al. | 2.65e-5 on t in [0, 0.5] (5 windows, 30,883 s); 6.51e-4 with 20 windows | 5 x 30, 4,411 weights, Fourier features M = 10, RAD |
| DSGNAR | 5.12e-7, 16 intervals, 5,227 s on H100 | SIREN 4 x 70, 15,265 weights |
| PINNacle | 9.57e-1 best | fails for all methods there |
NOT RUN in D12.

### Convection u_t + beta u_x = 0, [0, 2 pi] x [0, 1], u0 = sin x, periodic
| Source | beta | Error | Network / optimizer |
|---|---|---|---|
| Krishnapriyan et al. 2021, arXiv 2109.01050 | 30 | regular 8.97e-1; curriculum 2.02e-2 | 4 x 50 tanh, L-BFGS |
| same | 40 | regular 9.61e-1; curriculum 5.33e-2 | |
| Rathore et al. 2024, arXiv 2402.01868 | 40 | Adam 5.96e-2; L-BFGS 8.26e-3; Adam+L-BFGS 4.19e-3; +NNCG 1.94e-3 | 3 hidden layers, width 50 to 400 (best over widths); 41,000 iterations; 10,000 points; one Titan V | 
| jaxpi / expert's guide | 80 | 6.88e-4 | modified MLP, Fourier features, time-periodic embedding; 9 min |
https://arxiv.org/html/2109.01050 ; https://arxiv.org/html/2402.01868

### Reaction u_t = 5 u (1 - u), same domain, Gaussian start, periodic
| Source | Error |
|---|---|
| Krishnapriyan et al. 2021 | whole domain 9.79e-1; sequence-to-sequence 7.06e-2 |
| Rathore et al. 2024 | Adam 2.12e-2; L-BFGS 3.83e-2; Adam+L-BFGS 1.92e-2; +NNCG 9.92e-3 |

### Wave u_tt = 4 u_xx, unit square, u0 = sin(pi x) + 0.5 sin(4 pi x), at rest, u = 0 on the sides
| Source | Error | Network / optimizer / cost |
|---|---|---|
| PINNacle Wave1d-C | vanilla 5.88e-1; best 9.79e-2 (NTK weights) | 5 x 100, 20k Adam |
| SOAP paper 2502.00604 | 8.05e-6 (SOAP); 5.15e-5 (Adam) | PirateNet 3 x 256, RFF scale 10, 1e5 steps, batch 8,192; 4.35 h on A6000; test grid 200 x 128 |
| TINNs 2601.20361v2 | 6.71e-6 +- 7.65e-6 (TINN, 1,145 weights, LM, 0.77 h A6000); PirateNet+SOAP 2.88e-5 | |
| DSGNAR 2607.02194 | 1.20e-15 (float64, 11,225 weights, 635 s, H100); 5.41e-7 (float32, 5,085 weights, 70 s) | |
| Rathore et al. 2024 (mode 5 in place of 4) | Adam+L-BFGS 5.52e-2; +NNCG 1.27e-2 | 3 x (50 to 400) |

### Helmholtz u_xx + u_yy + k^2 u = q on [-1,1]^2, u = sin(pi x) sin(4 pi y), k = 1
| Source | Error | Network / optimizer / cost |
|---|---|---|
| quoted by Urban et al. as their ref. [57] | 8.21e-6 | 6 x 128, L-BFGS |
| Urban et al. 2405.04230v3, Table 5 | (6 +- 4)e-8 | 2 x 20 tanh, Adam 5k + SSBroyden 15k, batch 10,000; periodic conditions built in by cos/sin inputs |
| "Curvature-aware optimization", arXiv 2604.05230, Table 3 | NG 4.2e-9 (251 s); SPRING 2.0e-9 (540 s); SSBroyden 3.6e-9 (319 s); SOAP 4.2e-4 (1,038 s) | 4 x 30, 2,971 weights, Fourier feature m = 1 (periodic), 15,000 to 25,000 points, float64, GPU (H100 named for another table) |
| Wang, Teng, Perdikaris 2021, arXiv 2001.04536 (via ar5iv), Table 2 | plain (M1) 8.1e-2 to 3.1e-1; best 1.49e-3 (M4: annealed weights + their architecture, 7 x 100) | Dirichlet sides in the loss; Adam 40,000 iterations, batch 128, float32; mean of 10 runs. https://ar5iv.labs.arxiv.org/html/2001.04536 |
https://arxiv.org/html/2604.05230

### Poisson -Lap u = 2 pi^2 sin(pi x) sin(pi y), unit square, u = 0 on the sides
| Source | Error | Network / optimizer / cost |
|---|---|---|
| Mueller, Zeinhofer 2023, arXiv 2302.13163v2, Table 1 | ENGD median 2.4e-7 (min 1.0e-7, max 4.1e-7), 10 seeds; Adam 1.1e-3; BFGS 4.4e-4 | 1 hidden layer of 64, 257 weights; 900 + 120 points; 500 iterations; 43 s on an RTX 3080 laptop GPU, float64 |
https://arxiv.org/html/2302.13163v2

### Heat u_t = u_xx / 4, unit square, u0 = sin(pi x)
| Source | Error | Cost |
|---|---|---|
| Mueller, Zeinhofer 2023, Table 3 | ENGD median 6.3e-6 (min 2.3e-6, max 5.6e-1: one failure); Adam 1.0e-3; BFGS 1.4e-4 | 257 weights, 2,000 iterations, 2 min 48 s |
| AMStraMGRAM (s) | 2.3e-14 ("L2 error", a 1+1-D heat problem, setup not confirmed) | |
NOT RUN in D12. D10 ran the catalogue's heat (alpha = 0.1, not 0.25) to 1e-9 .. 1e-10 in 180 s.

### Others seen
- DSGNAR also: 5-D Poisson 3.0e-16, 10-D Poisson 6.0e-12, multi-scale Poisson 4.5e-14 (all float64, H100, 280 to 3,240 s).
- Curvature-aware optimization (2604.05230): Helmholtz (6,6) 2.8e-5; (10,10) NG 1.9e-5.
- Guzman-Cordero et al. 2025 (arXiv 2505.12149, NeurIPS 2025): ENGD with Woodbury, SPRING momentum, Nystroem; 5-D and 100-D Poisson (not opened).

## Reference accuracy (results/check_references.json)
- Allen-Cahn, Fourier collocation + DOP853 (rtol 1e-12), on the 512 x 201 test grid, relative L2 against the 4,096-point solve:
  512 points 1.1e-5; 1,024 points 3.4e-6; 2,048 points 7.0e-7. Tolerance 1e-9 against 1e-12: 2.4e-9.
  The convergence is slow because x^2 cos(pi x) has a kink at the periodic seam (u_x jumps from -2 to +2).
  D12 scores against the 4,096-point solve (its own error by extrapolation about 2e-7).
  Consequence: a 512-mode reference (what jaxpi, PirateNets, Urban et al. say they use) is itself about 1e-5 from the
  converged solution in my solve; published errors below 1e-5 on this problem are agreement with that reference.
  (My solve samples the initial condition on the grid; I did not reproduce Chebfun's.)
- Burgers Cole-Hopf quadrature: 2e-16 between resolutions.
- Closed forms: residual of the package's equation at the exact solution at rounding (<= 6e-14).
