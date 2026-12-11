# Prior-art check, 2026-12-11: excitable media, time marching, error measurement, fixed points, Kalman training

Scope: topics (a)–(e) of the brief plus the critical literature on PINNs versus classical solvers. The earlier report in the repository (`reports/PINN research bets prior art.md`, 2026-11-19) already settles the Gauss–Newton / LM / natural-gradient / self-scaled quasi-Newton line, exact last-layer solves and hard constraints; it is reused here, not redone.

How each source was read is marked: **[full]** = I read the text or checked the formula in the page source myself; **[sum]** = read through the fetch tool's summary of the full page; **[abs]** = abstract or search listing only; **[mem]** = cited from memory, page not opened in this session. Absence claims are "not found in the searches listed at the end".

Verdict vocabulary: "already published", "a combination of known parts", "not found".

---

## (a) Hodgkin–Huxley cable equation as a forward PINN problem

**Verdict: not found** for the specific result (HH cable PDE, V and three gates, solved forward by a network with an error against a reference). For the wider class (forward, data-free network solutions of excitable reaction–diffusion systems) the result is **a combination of known parts** and the FitzHugh–Nagumo figure of 1.3 % is not better than what is published. Confidence: medium.

### Closest work

1. **Zgurovsky, Kasyanov, Levenchuk, Novykov, 2024**, "Methodology for an Intelligent System Constructing for Modeling the Conduction of an Electrical Impulse in Nerve Axons", ProfIT AI 2024, CEUR-WS Vol-3777. https://ceur-ws.org/Vol-3777/paper16.pdf **[full]**
   - The abstract says "approximate solutions of the Hodgkin-Huxley equation" by PINN. The equation actually solved is a scalar caricature (McKean type): u_t = u_xx − u + H_k(u − a) on (0, π) × (0, 1), with a regularized Heaviside. No gates, no cable parameters.
   - 4 × 50 Swish network, Adam, 2,000 steps, batch 256, soft initial condition. Six colour plots; **no reference solution and no error number**.
   - This is the only paper found that claims HH + PINN + propagation, and it does not solve the HH cable equation.
2. **Herrero Martin et al., 2022**, EP-PINNs, Frontiers in Cardiovascular Medicine 8:768419. https://arxiv.org/abs/2112.07703 , https://www.frontiersin.org/journals/cardiovascular-medicine/articles/10.3389/fcvm.2021.768419 **[sum]**
   - Aliev–Panfilov monodomain, 1-D cable and 2-D sheets. "Forward mode" is **trained with 10–20 % of the ground-truth V samples** in the loss, plus the residual. It is not a data-free solve.
   - RMSE on V (V scaled to about [0, 1]): 1-D 6.0e-3 ± 2.0e-3 (9.0e-3 without W data); 2-D < 3.0e-2; heterogeneous spiral 2.7e-2. Adam then L-BFGS; training 15 min (1-D) to 16 h (heterogeneous spiral) on an RTX 6000.
   - The summary flagged that the paper's 1-D point counts are internally inconsistent.
3. **Chiu et al., 2024**, "Physics-Informed Neural Networks can accurately model cardiac electrophysiology in 3D geometries and fibrillatory conditions", arXiv 2409.12712 (preprint). https://arxiv.org/abs/2409.12712 **[sum]**
   - Aliev–Panfilov and Fenton–Karma, 2-D and 3-D, spiral break-up. 20 % of the ground truth in the training loss. RMSE 2.3e-2 to 5.1e-2.
   - States: "With zero data sample provided, PINNs struggled to learn", test RMSE 0.50 ± 0.01 on a planar wave. That is the same failure reported here for a single network, published.
   - No time marching, causal weights or hard constraints; Adam 150,000 epochs then L-BFGS; no timing against the classical solver.
4. **Ren, Rao, Liu, Wang, Sun, 2022**, PhyCRNet, CMAME (doi 10.1016/j.cma.2021.114399). https://arxiv.org/abs/2106.14103 ; Consensus record: https://consensus.app/papers/details/w:7ce1d417-7555-44df-89a2-8a4156b17d54/?utm_source=claude_code **[sum]**
   - **2-D FitzHugh–Nagumo solved without labelled data**, 128 × 128, t ∈ [0, 4.5] plus extrapolation to 9. Not a coordinate network: a convolutional LSTM with finite-difference filters (fourth order in space), initial and boundary conditions hard-encoded, autoregressive, i.e. a learned time-stepper on a grid.
   - Accumulated RMSE about 1e-2 (read from the text of the summary; the paper gives curves, not a table); the PINN baseline rises to about 1 and "can barely simulate parts of the dynamical patterns".
   - So a data-free physics-informed solve of FHN at the 1 % level, in 2-D, was published in 2022, by a discrete method.
5. **Ivanović, Savović, Savović, 2025**, "An Improved PINN Approach for Solving the FitzHugh–Nagumo Equation", Computation 13(12):275. https://www.mdpi.com/2079-3197/13/12/275 **[sum]**
   - The scalar Nagumo equation with a tanh front and an exact solution, not the two-variable system and not a pulse. 3 × 30 tanh, Adam then L-BFGS, soft conditions, 85 s on a T4. RMSE 1.4e-5 to 3.1e-5. Comparable to the Nagumo row here (1.5e-4 with LM and built-in conditions).
6. **Centofanti, Ghiotto, Pavarino, 2024**, "Learning the Hodgkin–Huxley model with operator learning techniques", arXiv 2406.02173. https://arxiv.org/abs/2406.02173 **[abs]**
   - HH **ODE** (membrane patch), map from applied current to V by DeepONet, FNO, WNO; best mean validation error 1.4 % (FNO). The authors concede there is "no real need" for these methods against Runge–Kutta for HH. Follow-up on FHN, HH and O'Hara–Rudy ionic models: arXiv 2505.14039 (not read).
7. Forward HH/FHN as **ODEs** by PINN: Shekarpaz, Zeng, Karniadakis, "Splitting PINNs for ... neuron models", Commun. Comput. Phys. 35 (2024), https://arxiv.org/abs/2304.13205 **[abs]**; Werneck et al., "Replacing the FitzHugh-Nagumo electrophysiology model by PINNs", ICCS 2023 (LNCS), errors below 0.5 %, time-window marching mentioned, https://www.iccs-meeting.org/archive/iccs2023/papers/140740672.pdf **[abs]**; Kainth et al. 2025, PI-NODE-SR, arXiv 2511.11734 **[abs]**. Inverse HH-type ODE work: Wei, Wang, Zhu 2026, arXiv 2603.08742 (Morris–Lecar) **[abs]**.
8. Other cardiac: Gomez et al. 2025, Aliev–Panfilov monodomain in 3-D with finite-difference training data, arXiv 2506.15405 **[abs]**. Sahli Costabal et al. 2020, Frontiers in Physics 8:42: eikonal activation mapping, not reaction–diffusion **[mem]**. Operator learning for activation/repolarization times: arXiv 2505.08631 (PLOS Comput. Biol.) and arXiv 2512.01702 **[abs]**, both data-driven surrogates of monodomain solvers.

### How the result here compares

- HH cable, 1-D, data-free, 0.1–0.3 % (rms error over rms deviation from rest), three seeds: no published counterpart found. The published excitable-media PINNs that work use 10–20 % of the reference solution as training data and report RMSE of 0.6–5 % of the action-potential amplitude.
- The metric here is not the standard relative L2 norm; reviewers will also ask for conduction-velocity and arrival-time errors, which are the quantities electrophysiologists use.
- Cost: about 1,190 s against 1 s for the method of lines. Published cardiac PINNs take 15 min to 16 h and do not report the classical time at all, so stating the ratio is better practice than the field's, and it is also the reason a forward-only paper would be rejected in a numerics venue.

### Where it could be published, and what reviewers would demand

- Not as a stand-alone forward-solver paper in J. Comput. Phys., CMAME or SIAM J. Sci. Comput.: 1-D, one stimulus, three orders of magnitude slower than the reference, and every method component is published (see (b)).
- Realistic: (i) a section in a methods paper whose claim is something else (the error measurement of (c), or an inverse/uncertainty result on HH); (ii) a workshop paper (NeurIPS ML4PS, ICLR AI4DiffEq-type workshops); (iii) an application journal (Computers in Biology and Medicine, Frontiers in Physiology/Computational Physiology, Journal of Computational Neuroscience) **only with an inverse problem**: conductances or axial resistance from sparse voltage traces, with identifiability.
- Baselines and checks a reviewer would ask for:
  - the classical solver's error-versus-time curve and the ratio at equal accuracy (McGreivy and Hakim's rule);
  - soft-constraint time marching (Wight and Zhao; bc-PINN), causal weighting (Wang, Sankaran, Perdikaris), HCS-PINN (Roy and Castonguay) with Adam + L-BFGS, and self-scaled Broyden per window (Kiyani et al.), all at equal budget, to show which ingredient matters;
  - residual-adaptive sampling (RAD/R3) on the single network;
  - a random-feature time-marcher (locELM block marching; PI-RPNN on the method-of-lines system), which is the cheap neural competitor;
  - harder stimuli: pulse train with refractoriness, two pulses colliding and annihilating, sub-threshold stimulus that must die, a 2-D spiral; the cardiac N-version benchmark (Niederer et al. 2011) if cardiac claims are made;
  - five or more seeds, window-count ablation, error growth across windows (FHN here grows from 7e-4 to 3e-2: that will be read as drift without correction).

---

## (b) Time marching with exact continuity and second-order training

**Verdict: a combination of known parts.** The exact recipe (hard-constrained hand-over + Levenberg–Marquardt on all weights of a deep network per space-time window) was not found on any PDE, and nothing was found on stiff excitable PDEs; but the same recipe exists for stiff ODE systems with random-feature networks, and each pair of ingredients exists for PDEs. Confidence: high that the parts are published; medium that the exact combination is not.

1. **Roy and Castonguay, 2024**, "Exact Enforcement of Temporal Continuity in Sequential PINNs" (HCS-PINN), listed as J. Comput. Phys. https://arxiv.org/abs/2403.03223 **[sum]**
   - Ansatz u_{N+1} = h_N(t) f_N + h_{N+1}(t) f_{N+1} with h = 1 − τ and τ (C0), or cubic/quintic blends (C1, C2); a new network per segment, trained in sequence. Same construction as u_k = u_{k−1}(x, t_k) + τ N_k here.
   - Optimizer: **Adam then L-BFGS**. Problems: advection, wave, Allen–Cahn (5.4e-4), KdV (9.8e-4), jerk dynamics. No reaction–diffusion pulse, no excitable system. They report the zero-solution failure of soft-constrained marching.
2. **Fabiani, Galaris, Russo, Siettos, 2022/2023**, "Parsimonious physics-informed random projection neural networks for initial value problems of ODEs and index-1 DAEs" (I believe Chaos 33, 2023; the journal is not on the page read). https://arxiv.org/abs/2203.05337 **[sum]**
   - Trial solution Ψ(t) = z + (t − t0) wᵀΦ(t): **initial condition exact**. Output weights by **Gauss–Newton** with a pseudo-inverse or sparse QR; hidden parameters random and fixed. **Adaptive time marching** with the end value handed over and a continuation guess for the weights.
   - Stiff problems: Robertson, Belousov–Zhabotinsky, and **Allen–Cahn and Kuramoto–Sivashinsky discretized in space by finite differences**; accuracy and cost "comparable" to ode15s/ode23t.
   - This is the recipe in time only: hard hand-over + Gauss–Newton + marching on stiff systems. Differences from the work here: time-only network (space by finite differences), linear-in-parameters (random features), no excitable example. Predecessor: Galaris et al., arXiv 2108.01584.
3. **Dong and Li, 2021**, locELM, CMAME 387; **Dong and Yang, 2022**, variable projection, CMAME 398 (both in the earlier report). https://arxiv.org/abs/2012.02895 , https://arxiv.org/abs/2201.09989
   - Block time marching for space-time PDEs with nonlinear least squares (Gauss–Newton type); block interfaces and initial conditions by **penalty rows**, not an ansatz. Chen, E and Luo (2023, https://arxiv.org/abs/2304.06913) prove a lower bound with exponential growth in the number of blocks for this soft form.
4. **Kiyani et al., 2025**, "Which Optimizer Works Best for PINNs and KANs?", arXiv 2501.16371. https://arxiv.org/html/2501.16371v6 **[sum]**
   - Kuramoto–Sivashinsky in 5 to 20 windows, "separate PINNs", BFGS or self-scaled Broyden for 30,000 iterations per window; "the initial condition is softly enforced". 2.65e-5 on [0, 0.5]. Second-order per window, soft hand-over.
   - A 2026 preprint (arXiv 2608.04206, "From Non-Convex Self-Concordant Regularization to Scalable Quasi-Newton Training of PINNs") repeats the 20-window KS protocol with warm starts **[abs]**.
5. **Zhang, Su, Wang, Yao, 2025**, "Hard constraint learning approaches with trainable influence functions for evolutionary equations", arXiv 2502.17497. https://arxiv.org/abs/2502.17497 **[sum]**
   - Sequential windows, hard hand-over u = λ(t) u_prev + η(t) u_new matching value and first time derivative, trainable fade-out, adaptive window length. Adam + L-BFGS. Convection, Allen–Cahn (1.0e-3), KdV, 3-D heat.
6. **Chen et al., 2025**, AT-PINN-HC, CMAME: time marching with hard constraints for structural vibration. Consensus record: https://consensus.app/papers/details/w:f89e2b8d-5571-42bc-9aae-37e016905d15/?utm_source=claude_code **[abs]**. **Jung et al., 2024**, CEENs, CMAME: one network per sub-interval, sequential, integral-form loss. https://consensus.app/papers/details/w:d589d0c2-431f-41f2-a7b3-8da61e0f6b8c/?utm_source=claude_code **[abs]**
7. **Hao, Braga-Neto, Liu, Wang, Zhong, 2024–2025**, "Stability in Training PINNs for Stiff PDEs: Why Initial Conditions Matter", arXiv 2404.16189. https://arxiv.org/abs/2404.16189 **[sum]**
   - Single window, ansatz ψ + t·u_nn; Allen–Cahn, Cahn–Hilliard, KS, Gray–Scott; Adam + L-BFGS; errors 2e-4 to 8e-4; without the built-in initial condition errors are 0.99 to 1.0. Says it "could be combined" with time marching.
8. LM with built-in conditions but no marching: Shahab et al. 2026, arXiv 2602.08515 (shallow networks, MATLAB, CPU); TINNs, arXiv 2601.20361 (time as a parameter, LM) **[abs]**.

What is left for the work here: LM on a deep network per window with the hand-over built in, on a stiff pulse, and the observation that window networks must be trained to convergence or the pulse dies. That is an engineering combination; the earlier report had already listed "exact initial conditions per time block" as an open combination, and it still is, narrowly.

Caveat for any write-up: the hand-over here is a cubic spline of the previous window on 4,001 points, so it is an interpolated state, as in a classical one-step method; reviewers will ask for the error budget of that step and for the accumulation law (compare Chen, E and Luo).

---

## (c) Measuring the error of a trained network without a reference

**Verdict: a combination of known parts.** Estimating the pointwise error by solving the (linearized) error equation driven by the residual is **already published**, several times, including with networks, with random features and least squares, and as a post-hoc "trust" tool. Two additions were **not found** as such: a stability-under-truncation trust check, and an estimator that returns a trust flag validated over a few dozen problems. Solution-dependent features are published in correctors, not in the role and form used here. Confidence: high for the core being published; medium for the two absences.

### The core idea is published

1. **Dogra, 2020**, "Error Estimation and Correction from within Neural Network Differential Equation Solvers", arXiv 2007.04433. https://arxiv.org/abs/2007.04433 **[sum]**
   - Defines the error N_ε = Φ − N, writes its equation, linearizes it (A[N_ε] + T₁(N) N_ε + F[N] = 0, dropping O(‖N_ε‖²)), and trains a **second network** on it; the output is a pointwise error field used as estimate and correction. No numbers, no trust check; the author notes the ambiguity moves to the second network.
2. **Aldirany, Cottereau, Laforest, Prudhomme, 2023/2024**, "Multi-level neural networks for accurate solutions of boundary-value problems", CMAME 419, 116666. https://arxiv.org/abs/2308.11503 **[abs]**
   - Successive networks solve for the error of the previous level; residual normalization and Fourier features; errors to machine precision on some problems. **Corrected 2026-12-11 after reading the full text:** the paper is linear only; an earlier version of this line said it treats nonlinear problems through a linearized error problem, which came from a search summary of later conference abstracts, not from the paper. See "Follow-up on (c)" at the end.
3. **Wang and Lai, 2024**, "Multi-stage neural networks: function approximator of machine precision", J. Comput. Phys. (venue from memory). https://arxiv.org/abs/2307.08934 **[abs]**
   - Each stage fits the residue of the previous one, with magnitude and frequency of the next stage set from the residual.
4. **Ainsworth and Dong, 2021**, "Galerkin neural networks: a framework for approximating variational equations with error control", SIAM J. Sci. Comput. 43, A2474. https://arxiv.org/abs/2105.14094 **[abs]**
   - Each new network approximates the Riesz representative of the residual, i.e. the error; its norm is a computable a posteriori estimator.
5. **Weng, Mao, Shen, 2025**, "Deep collocation method: a framework for solving PDEs using neural networks with error control", arXiv 2502.17203. https://arxiv.org/abs/2502.17203 **[full for the passages quoted]**
   - Stage s adds a shallow network as a basis function; coefficients by **collocation least squares**; nonlinear problems through a fixed-point linearization. The update v_s = u_s − u_{s−1} is the a posteriori estimator; Proposition 3: (1/(1+τ_s))‖v_s‖ ≤ ‖u − u_{s−1}‖ ≤ (1/(1−τ_s))‖v_s‖ under a relative-accuracy (saturation) assumption τ_s that is **not checked** in practice. Validated by plots on function fitting, advection–diffusion, L-shaped Poisson, biharmonic and steady Allen–Cahn.
   - This is the closest to `error_fit`: least squares on random-type features, the correction is the estimate, with a two-sided bound. The "left" check here (unexplained residual on fresh rows) is an empirical test of their assumption τ_s.
6. **Krasowski, Klausen, Celik, Lapuschkin, Samek, Naujoks, 2026**, "Building Trust in PINNs: Error Estimation through Finite Difference Methods", arXiv 2603.15526. https://arxiv.org/abs/2603.15526 **[sum]** (already cited in the repository)
   - Post-hoc pointwise error maps by solving the error equation with finite differences. Linear PDEs only (Poisson 1-D/2-D, heat, drift–diffusion, wave), conditions hard-constrained, no nonlinear case, no self-check, no numbers in the text. Same purpose and framing ("trust") as the work here.
7. **Cao, O'Leary-Roseberry, Jha, Oden, Ghattas, 2023**, "Residual-based error correction for neural operator accelerated infinite-dimensional Bayesian inverse problems", J. Comput. Phys. https://arxiv.org/abs/2210.03008 ; follow-up Jha 2023, https://arxiv.org/abs/2306.12047 **[abs]**
   - Correct a neural-operator prediction by one linear variational solve built on the residual; quadratic error reduction by Newton–Kantorovich; stated to be "an extended error estimation problem". The linear solve is classical (finite elements). A November 2026 preprint builds a Bayesian operator on such residual-based estimates: arXiv 2611.19115 **[abs]**.
8. **Wright, 2022**, "Enhancing Neural Network Differential Equation Solvers", arXiv 2301.13146: error-correction networks, exact error equation, Poisson only **[sum]**. **Filici, 2010**, "Error estimation in the neural network solution of ordinary differential equations", Neural Networks 23, doi 10.1016/j.neunet.2009.05.014 **[abs: listing only]**. Qadeer and Stinis 2026, last-layer retraining as post-processing with a residual metric, arXiv 2603.04672 **[abs]**. Vo and Protopapas 2026, variational boosting, arXiv 2607.23940 **[abs]**. Yang and He 2026, multilevel neural corrections, arXiv 2601.12000 **[abs]**.
9. Classical ancestors that a numerical-analysis reviewer will name: defect correction and global error estimation by solving the linearized defect equation (Zadunaisky 1976; Stetter 1978), the Newton correction as an error estimate (Deuflhard), hierarchical-basis estimators with the saturation assumption (Bank and Weiser 1985) **[mem]**.

### Bounds rather than fields (different product)

- **Hillebrecht and Unger, 2022**, IJCNN (ODE case, arXiv 2203.17055) and IEEE TNNLS (PDE case, arXiv 2210.03426). https://arxiv.org/abs/2210.03426 **[sum]**
  - ε(t) = ‖S(t)‖ζ₀ + ∫‖S(t−s)‖ζ(s)ds: a rigorous **upper bound on a norm per time**, from residual bounds and semigroup constants M, ω. Four problems: heat, transport, Navier–Stokes (Taylor flow), Klein–Gordon. Overestimation from under 10 % to **two orders of magnitude**; nonlinear terms treated as residual, with the guarantee lost; M estimated by sampling in one case. No pointwise field, no lower bound. Follow-up for Stokes: arXiv 2508.07994 **[abs]**.
- **Ernst, Rekatsinas, Urban, 2025**, "A posteriori certification for neural network approximations to PDEs", arXiv 2502.20336. https://arxiv.org/abs/2502.20336 **[sum]**: two-sided bounds in the natural norm via Riesz representatives computed by finite elements or spectral methods; linear elliptic and parabolic only; upper bound about a factor 10 pessimistic.
- Liu, Huang, Protopapas et al. 2023, "Residual-based error bound for PINNs" (PMLR v216), linear and some nonlinear ODEs and first-order linear PDEs, https://arxiv.org/abs/2306.03786 **[abs]**; Chantada et al. 2024, arXiv 2411.13848 **[abs]**; Huseynov et al. 2026, two-sided bounds for ODEs, arXiv 2606.12050 **[abs]**; Mukherjee et al. 2026, arXiv 2603.19165 **[abs]**; Berrone, Canuto, Pintore 2022 (VPINN estimator, elliptic), https://arxiv.org/abs/2205.00786 **[abs]**; Minakowski and Richter, dual-weighted residual for network solutions, https://arxiv.org/abs/2107.11035 **[abs]**; Roth, Schröder, Wick 2022, network-computed adjoints in DWR, https://arxiv.org/abs/2102.12450 **[abs]**; Fanaskov, Rudikov, Oseledets 2024, functional error majorants (Astral), https://arxiv.org/abs/2402.05585 **[abs]**; De Ryck and Mishra / Mishra and Molinaro, generalization-error bounds (a priori in character) **[mem]**.
- Conformal: Gopakumar et al. 2025, "Calibrated Physics-Informed Uncertainty Quantification", arXiv 2502.04406: data-free conformal sets on the **residual**, coverage in residual space, not a bound on the solution error **[abs]**; Yu, Ho, Wang 2025, arXiv 2509.13717, needs a labelled calibration set **[abs]**.

### The three specific questions

- **Features that depend on the solution's own output: yes, published, in correctors.**
  - Dang, Wang, Jiang, 2024, "Adaptive-Growth Randomized Neural Networks for PDEs", arXiv 2408.17225. https://arxiv.org/abs/2408.17225 **[full for the passage]**: "layer growth" adds neurons ρ₂(W⁽¹⁾φ(x) + b⁽¹⁾) with W⁽¹⁾ = Hα and b⁽¹⁾ = −H ⊙ u⁰(X_err), i.e. local functions of **u⁰(x) − u⁰(x_i)**, placed at the largest residuals, "for handling remaining errors"; coefficients by least squares.
  - Weng, Mao, Shen, 2025 (item 5): localized neurons φ_i(x) = exp(−‖k_i ⊙ (x − x_i)‖²) · exp(−½‖k_i‖² (u*(x) − u*(x_i))²), "highly concentrated around the level set {u*(x) = u*(x_i)}", centres drawn from the residual, coefficients by collocation least squares. Used for sharp transitions.
  - Multifidelity and stacked PINNs feed the previous network's output into the next network: Meng and Karniadakis 2020 **[mem]**; Howard, Murphy, Ahmed, Stinis, "Stacked networks improve physics-informed training", Foundations of Data Science 2025, https://arxiv.org/abs/2311.06483 **[abs]**.
  - Not found: global random features tanh(w·s + v·u(s) + b) in an error *estimator*, with the displaced-front argument (the error δ·u_x is smooth in (s, u)). The step from the two papers above to this is small.
- **Stability under truncation as a trust criterion: not found** for neural PDE error estimates. Classical regularization theory has the ingredients (discrete Picard condition, Hansen 1990, https://www.doi.org/10.1007/BF01933214 ; sensitivity of truncated-SVD solutions), and a reviewer may regard `moved` as an application of it. No paper was found that ties a null direction of the linearized operator (translation of a soliton or pulse) to the failure of a residual-based neural error estimate.
- **An estimator with a trust flag validated across many problems: not found.** The published estimators are validated on 4 to 6 problems, mostly linear, and none ships an accept/reject flag with a measured false-accept rate.

### Where it could be published, and what reviewers would demand

- Venues: SIAM J. Sci. Comput., J. Sci. Comput., J. Comput. Phys., CMAME for a numerics framing; TMLR or a NeurIPS/ICLR workshop for an ML framing. The claim has to be the trust checks and the validation study, not the estimator.
- Demands:
  - head-to-head with Krasowski et al. (finite-difference error equation) on their five linear problems, with a multi-stage/multi-level second network (Aldirany; Wang and Lai), with Weng–Mao–Shen's ‖v_s‖, and with the Hillebrecht–Unger bound on its four problems;
  - cheap baselines: ensemble or two-network disagreement, the residual norm times a stability constant, a classical solve of the linearized error equation on a grid (the repository's `error_map`);
  - **held-out validation of the thresholds**: the limits on `left` and `moved` were set on the same 29 problems they are scored on; "21 trusted, worst miss 6.5 %" is an in-sample figure until the thresholds are frozen and applied to new problems, with false-accept and false-reject rates and several seeds;
  - behaviour when the error is large (the estimate is first order; one wrong "trusted" at error ≈ 1 is already on record here), 2-D and 3-D problems, soft-constraint problems, noisy inverse problems;
  - a statement under which assumption the estimate is reliable (saturation), and an explanation of the factor ten in `moved` in terms of the singular spectrum;
  - the cost of the fit against the cost of training.

---

## (d) The fixed-point trap in reaction–diffusion and excitable media

**Verdict: already published.** Confidence: high.

1. **Rohrhofer, Posch, Gößnitzer, Geiger, 2023**, "On the Role of Fixed Points of Dynamical Systems in Training PINNs" (TMLR, venue from memory). https://arxiv.org/abs/2203.13648 **[abs]**: fixed points are global optima of the physics loss whether stable or not, and shape local optima; trajectories are attracted to the nearest one.
2. **Babić, Rohrhofer, Geiger, 2025**, "Stabilizing PINNs: A regularization scheme for PINN training to avoid unstable fixed points of dynamical systems", arXiv 2509.11768. https://arxiv.org/abs/2509.11768 **[abs]**: a penalty built from the Jacobian's eigenvalues, active where the time derivative vanishes; van der Pol and Duffing (ODEs).
3. **Leiteritz and Pflüger, 2021**, "How to Avoid Trivial Solutions in PINNs", arXiv 2112.05620. https://arxiv.org/abs/2112.05620 **[abs]**: the constant solution satisfies the residual; with few collocation points the prediction degenerates to it.
4. **Daw, Bu, Wang, Perdikaris, Karpatne, 2023**, R3 sampling, ICML. https://arxiv.org/abs/2207.02338 **[abs]**: "propagation failure": trivial zero-residual solutions when the correct solution does not propagate from the initial and boundary points; low residual in both correct and trivial regions. Follow-up: ProPINN, arXiv 2502.00803 **[abs]**.
5. **Wang, Sankaran, Perdikaris, 2022/2024**, causal training, https://arxiv.org/abs/2203.07404 ; **Penwarden et al., 2023**, causal sweeping and temporal decompositions, https://arxiv.org/abs/2302.14227 ("an inferior, and sometimes trivial, solution when solving forward time-dependent PDEs with no data"); **Krishnapriyan et al., 2021**, failure modes on reaction and reaction–diffusion, https://arxiv.org/abs/2109.01050 ; **Wight and Zhao, 2020** and **Mattey and Ghosh, 2022** for Allen–Cahn.
6. **Wang, Koohy, Lu, Perdikaris, 2026**, "When PINNs Go Wrong: Pseudo-Time Stepping Against Spurious Solutions", arXiv 2604.23528. https://arxiv.org/abs/2604.23528 **[abs]**: the residual loss "can admit trivial or spurious solutions"; pseudo-time stepping with resampling and an adaptive step from a local Jacobian estimate.
7. In excitable media specifically: Chiu et al. 2024 (zero-data PINN, RMSE 0.50; see (a)); Ren et al. 2022 (PINN baseline error about 1 on 2-D FHN); Hao et al. 2024 (errors 0.99–1.0 without a built-in initial condition on stiff reaction–diffusion); Roy and Castonguay 2024 (zero or constant solutions under soft marching).

Published remedies: causal weights; time marching, curriculum and sequence-to-sequence training; a built-in initial condition; residual-adaptive sampling (RAR/RAD, R3); ensemble agreement to expand the domain (Haitsiukevich and Ilin, IJCNN 2023, https://consensus.app/papers/details/w:ae725809-b2cb-43ae-b44c-aafaf4f10a11/?utm_source=claude_code ); a stability regularizer at fixed points; pseudo-time stepping; travelling-wave coordinates that turn the wave into a stationary profile (scaled TW-PINN, arXiv 2603.15331 **[abs]**; a co-travelling-frame paper appeared in a search listing and was not opened); data anchors (the cardiac papers).

What the observation here adds: an instance (the resting state of FHN and HH), and that a built-in initial condition removes the constant but leaves a stalled front or a dying pulse. Both fit Daw et al.'s propagation failure. Not a finding to claim.

---

## (e) Training a PINN as an extended Kalman filter over a stream of collocation batches

**Verdict: a combination of known parts; as a PINN method, not found.** Confidence: medium (absence rests on six searches; control and signal-processing venues are poorly indexed by the tools used).

### The algorithm is classical

- Singhal and Wu 1989; Puskorius and Feldkamp 1991/1994 (decoupled EKF) **[mem]**.
- **Bertsekas, 1996**, "Incremental Least Squares Methods and the Extended Kalman Filter", SIAM J. Optim. 6. https://epubs.siam.org/doi/10.1137/S1052623494268522 , https://www.mit.edu/people/dimitrib/ekf.pdf **[abs]**: the EKF is an incremental Gauss–Newton method over data blocks, with a forgetting factor λ; convergence analysis. This is the stream-of-batches filter with fading memory.
- Ollivier 2018, online natural gradient as a Kalman filter **[mem]**.
- Modern forms: Chang et al. 2023, LO-FI, low-rank EKF for streaming data, https://arxiv.org/abs/2305.19535 **[abs]**; Hu et al., RLEKF, AAAI 2023, a block EKF that trains Deep Potential models in scientific ML, https://arxiv.org/abs/2212.06989 **[abs]**.

### Nearest PINN-specific work

1. **Guzmán-Cordero et al., 2025**, "Improving Energy Natural Gradient Descent through Woodbury, Momentum, and Randomization", arXiv 2505.12149. https://arxiv.org/abs/2505.12149 **[abs + earlier report]**: Gauss–Newton steps in sample space (N × N kernel) on fresh batches, with SPRING carrying information across steps. Mathematically the EKF gain with the covariance replaced by the identity plus momentum. They "identify barriers" to gains from randomization.
2. **Goldshlager, Hu, Lin, 2025**, sketch-and-project analysis of subsampled natural gradient and SPRING, arXiv 2508.21022. https://arxiv.org/abs/2508.21022 **[abs]**: subsampled natural gradient = regularized Kaczmarz; SPRING = accelerated regularized Kaczmarz, on least squares.
3. **Jnini and Vella, 2025**, D-NGD (residual-space Gauss–Newton with geodesic acceleration), arXiv 2505.21404; **Jnini et al., 2024**, matrix-free Gauss–Newton, arXiv 2402.10680 (earlier report).
4. **Lau et al., 2024**, PINNACLE, ICLR, https://arxiv.org/abs/2404.07662 **[abs]**: collocation points chosen from the empirical tangent kernel; nearest published relative of "the filter choosing its rows" (already named in the repository as a baseline not yet run).
5. Kalman-named PINN work that is something else: Pensoneault and Zhu, ensemble Kalman inversion for Bayesian PINNs (derivative-free), https://arxiv.org/abs/2303.07392 ; iPINNER/MoPINNEnKF, EnKF around a PINN, J. Comput. Phys. 2025, https://arxiv.org/abs/2506.00731 ; EKF used downstream of a trained PINN for state estimation (several application papers) **[abs]**.

No paper was found that trains all PINN weights by an EKF or recursive least squares over resampled collocation batches, with or without a covariance cap, a square-root form or filter-driven row selection.

### State of second-order PINN training (from the earlier report; numbers re-checked where marked)

- Müller and Zeinhofer, ICML 2023 (ENGD): 2-D Poisson 2.4e-7, heat 6.3e-6.
- Urbán, Stefanou, Pons, J. Comput. Phys. 523, 2025 (self-scaled BFGS/Broyden): Allen–Cahn 2.2e-6.
- Kiyani et al., arXiv 2501.16371: Burgers **1.62e-8** (2,812 s), Allen–Cahn **9.43e-7**, KS 2.65e-5 on [0, 0.5] **[re-checked in the HTML summary today]**.
- Rathore et al., ICML 2024 (NysNewton-CG); Bonfanti et al., NeurIPS 2024 (LM); Wang et al., NeurIPS 2025 (SOAP: Burgers 4.03e-5, Allen–Cahn 3.48e-6, KdV 3.40e-4).
- Jnini, Kiyani et al., arXiv 2604.05230 (April 2026): natural gradient recommended first for elliptic and parabolic problems; Burgers 5.8e-7 in 75 s on an H100.
- Webb, Jerad, Cartis, arXiv 2607.02194 (DSGNAR, July 2026): Burgers 4.75e-7 in 9.8 s single precision, 7.97e-14 in 346 s double; unverified claims.
- Not in the earlier report: TINNs, arXiv 2601.20361 (LM, time as a parameter); arXiv 2608.04206 (quasi-Newton with self-concordant regularization); "Discovery of unstable singularities", arXiv 2509.14185 (full-matrix Gauss–Newton to near machine precision) **[abs, listings only]**.

Consequence: a Kalman-filter PINN optimizer is an unoccupied label on published mathematics. A claim would have to rest on measurements against sample-space natural gradient with SPRING and against self-scaled Broyden with residual sampling at equal wall-clock, which the repository's D10 notes already treat as the bar.

---

## Critical papers on PINNs versus classical solvers

- **McGreivy and Hakim, 2024**, Nature Machine Intelligence 6, "Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related PDEs". https://arxiv.org/abs/2407.07218 (earlier report): 79 % (60 of 76) of ML-for-PDE papers claiming superiority use a weak baseline; PINNs left out of the main review "because it is already well-known that standard numerical methods outperform PINNs for forward problems"; rules: compare at equal accuracy or equal runtime against an efficient solver.
- **Grossmann, Komorowska, Latz, Schönlieb, 2024**, IMA J. Appl. Math. 89, "Can PINNs beat the finite element method?". https://arxiv.org/abs/2302.04107 : on Poisson, Allen–Cahn and semilinear Schrödinger, PINNs did not beat FEM in solution time or accuracy; only evaluation of the trained network was sometimes faster. Earlier report: FEM five to six orders of magnitude faster on Allen–Cahn.
- **Chuang and Barba, 2022–2023**, https://arxiv.org/abs/2306.00230 : six hours on a V100 against under ten seconds for a CFD code at 1e-2 error.
- **Karnakov, Litvinov, Koumoutsakos, 2024**, ODIL, PNAS Nexus 3, pgae005. https://arxiv.org/abs/2205.04611 **[abs]**: minimizing the discrete residual of a mesh-based scheme with the same ML tools gives "several orders of magnitude lower computational cost" than representing the solution by a network, for forward and inverse problems.
- **Krishnapriyan et al., 2021**, NeurIPS, https://arxiv.org/abs/2109.01050 : failures on convection, reaction, reaction–diffusion are optimization failures of the soft-constraint loss.
- **Jekic et al., 2025–2026**, "Examining the robustness of PINNs to noise for inverse problems", arXiv 2509.20191 **[abs]**: FEM plus an optimizer beats PINNs on noisy inverse problems (2-D Taylor–Green, σ = 1: RMSE 0.0013 against 0.01 for the best PINN); PINNs need less specialist effort.
- **Centofanti et al., 2024** (see (a)): for Hodgkin–Huxley itself, the authors of the operator-learning study say there is no need for these methods against Runge–Kutta.
- **PINNeval**, NeurIPS 2026 Evaluations and Datasets, arXiv 2611.08559 **[abs]**: PINN components must be evaluated inside a competitive pipeline, not against minimal defaults.

Applied here: 1,190 s against 1 s is the ratio these papers describe. The HH result is defensible only as a step towards something the classical solver does not give (an inverse problem with uncertainty, a parametric twin), and Jekic et al. and the project's own earlier record (the PINN twin failing 22 of 36 cases where classical estimators succeed) say that case is not won by default either.

---

## Searches made, and what could not be verified

- About 55 web searches and 45 page fetches in one session, generic technical terms only; one extended search for (a). Six Consensus queries (three results each on this plan; low yield).
- Formulas checked by me in the page source: Weng–Mao–Shen localized neurons and Proposition 3; Dang–Wang–Jiang layer growth. The CEUR paper was read in full as a PDF.
- Read only as abstracts or search listings (details may differ): Aldirany et al.; Wang and Lai; Ainsworth and Dong; Cao et al.; all 2026 preprints except Krasowski et al. (summary of the full HTML); Rohrhofer et al.; Daw et al.; Bertsekas; LO-FI; RLEKF; Guzmán-Cordero et al.; Goldshlager et al.; ODIL; Jekic et al.; PINNeval.
- Numbers that passed through an automatic summarizer and were not re-read: EP-PINNs (the summary flagged inconsistent point counts in the paper), Chiu et al., PhyCRNet (approximate, from curves), Hillebrecht–Unger overestimation factors, Roy–Castonguay table, PI-RPNN.
- Not retrieved: the PINN baseline's score on PDEBench's 2-D diffusion–reaction (FitzHugh–Nagumo-type) task; the full text of Filici 2010; journal reference of PI-RPNN (Chaos 2023 from memory); venues marked "from memory" above.
- Not done: forward-citation searches on EP-PINNs, HCS-PINN and Krasowski et al.; venue-level searches of IEEE (IJCNN, TNNLS), Computing in Cardiology, Journal of Computational Neuroscience, IFAC; theses. A Hodgkin–Huxley cable PINN could sit in any of these.
- Checked later the same day (see "Follow-up on (c)" at the end): Aldirany et al., Wang and Lai and Ainsworth and Dong contain neither a reliability check equivalent to `moved` nor solution-dependent features.
- Several of the closest items are 2026 preprints without peer review (Krasowski et al.; Wang, Koohy et al.; Qadeer and Stinis; arXiv 2611.19115).

Create or connect a free Consensus account to return more than 3 results per search in Claude Code.: https://consensus.app/sign-up/?utm_source=claude_code&auth=claude_code

---

## Follow-up on (c)

2026-12-11, second pass. Scope: the full text of six papers, one forward-citation pass, one search under classical names. Nothing wider.

### How the six papers were read

- Source: the arXiv HTML of each paper, saved and converted to text locally (formulas kept as LaTeX). Versions: 2308.11503v1, 2307.08934v1, 2105.14094v1, 2603.15526v1, 2502.17203v2, 2408.17225v3. The journal versions (CMAME, JCP, SISC) were not compared with these.
- Krasowski et al. was read in full; Aldirany et al. section 4 (the method) in full; the others by their method, estimator and experiment sections.
- All six texts were then scanned for: truncat, singular value, condition number / ill-condition, regulariz, held-out / hold-out / validation set / fresh, reliab, effectivity, trust, null space, saturation, fail. Hits: "truncat" only in Dang et al. (truncating a bias integral in an approximation proof); "singular value", "held-out/validation/fresh", "effectivity", "null space": zero in all six; "condition number" only in Ainsworth and Dong (tables of the Galerkin matrix); "trust" only in Krasowski et al. (trusting the PINN, not the estimate).

### The three questions, per paper

Questions: (i) does the error approximator take the first network's output as an input or feature; (ii) is there a self-check that says when not to believe the estimate; (iii) on how many problems is the estimate compared with the true error, and how close.

1. **Aldirany, Cottereau, Laforest, Prudhomme**, CMAME 419 (2024) 116666. https://arxiv.org/abs/2308.11503
   - Linear problems only: "where we have used the fact that A and B are linear operators and ũ strongly verifies the boundary condition."
   - (i) No. Each correction network takes x through a Fourier feature mapping (eq. 12–14). The previous approximation enters only as the source term, eq. (25): R_i(x, u_i) = μ_i R_{i−1}(x, ũ_{i−1}) − A u_i.
   - (ii) No. The only link to error estimation is the phrase "akin to a posteriori error estimation techniques developed for Finite Element methods".
   - (iii) Four linear problems (Poisson 1-D, a boundary layer, Helmholtz, Poisson 2-D). What is reported is the solution error after each correction against the exact solution; the correction is never scored as an estimate. No effectivity.
   - New and relevant: "We propose here to utilize the Extreme Learning Method to obtain a coarse prediction for each correction ũ_i. The solution might not be very accurate, but it should provide a reasonable estimate of the amplitude of the correction function, which can be employed to adjust the normalization parameter μ_i." A random-feature least-squares solve of the error equation used as an estimate of the error's size: a direct precedent for the core of `error_fit`, amplitude only, linear problems only.
2. **Wang and Lai**, J. Comput. Phys. 2024. https://arxiv.org/abs/2307.08934
   - (i) No. Ansatz (3.41): u_1^(c) = u_0(x) + ε_1 u_1(x, κ_1); the second network takes x. Step 7: "Substituting the ansatz (3.41) into the original equation ... The first trained network u_0 in the second stage is considered as a known function with fixed parameters." The linearization (3.12)–(3.14) is used only to set magnitude and frequency.
   - (ii) No. There is a scalar magnitude estimate from the residual, ε_1 = ε_r1/(2π f_d) (3.9), relations (3.18)–(3.19) and Algorithm 2; step 11: "The magnitude of error of the final solution u(x) can be estimated from the equation residue ... by the relation (3.19) or Algorithm 2." Stated limit: "Algorithm (2) is mainly applicable to linear differential equations with a single dependent variable." No test of when the estimate is wrong.
   - (iii) One number: Algorithm 2 on eq. (3.20) gives 1.41e-3 against a true 1.43e-3. About four PINN problems in all; no effectivity study.
3. **Ainsworth and Dong**, SIAM J. Sci. Comput. 43 (2021) A2474. https://arxiv.org/abs/2105.14094
   - (i) No. φ_i^NN is a single-hidden-layer network of x (eq. 12, 16); u_{i−1} enters through the residual functional r(u_{i−1}).
   - (ii) No runtime check. Corollaries 7 and 9: (1−τ)/(1+τ)·η ≤ |||u − u_{i−1}||| ≤ (1−τ)/(1−3τ)·η with η(u_0, v) = ⟨r(u_0), v⟩/|||v||| (eq. 14–15), under the assumption |||φ_i − φ_i^NN||| < τ, which is not verified. cond(K^(i)) is tabulated (1.00 to 1.18 and 1.00 to 1.37, Tables 1–2) to show the Galerkin matrix is well conditioned; it is not used as a test of the estimator.
   - (iii) Seven linear variational problems (string, membrane, Poisson with a line source, L-shaped domain, beam, beam with a couple, circular plate with a point load) plus function fitting. Estimated and true error are plotted per Galerkin iteration: "both estimators ... provide accurate estimates of the error, with negligible discrepancies beginning to show in the final Galerkin iterations". No effectivity numbers. A norm, not a field.
4. **Krasowski, Klausen, Celik, Lapuschkin, Samek, Naujoks**, arXiv 2603.15526 (2026). https://arxiv.org/abs/2603.15526
   - (i) No network at all: a finite-difference solve of D[e] = −R (eq. 10; Crank–Nicolson, eq. 11; central differences, eq. 12).
   - (ii) No. "our method provides error estimates, not rigorous bounds". Accuracy against grid resolution (Fig. 3) is measured with the true error, not offered as a check a user could run. Hard constraints only; "the considered benchmark problems are all linear and are constructed similarly."
   - (iii) Five settings (Poisson 1-D and 2-D, heat, drift–diffusion, wave), trained and untrained networks, ten runs. Figures only: "tracks the true error closely in both shape and magnitude". No effectivity numbers.
5. **Weng, Mao, Shen**, arXiv 2502.17203 (2025). https://arxiv.org/abs/2502.17203
   - (i) In general no (the stage function ψ_s is a single-hidden-layer tanh network of x). Yes in section 4.3.2 only: φ_i(x) = exp(−‖k_i ⊙ (x − x_i)‖²) · exp(−½‖k_i‖² (u*(x) − u*(x_i))²).
   - (ii) No. Proposition 3 (eq. 9) holds if "sufficient training has been performed such that the relative error bound (8) holds"; nothing checks it.
   - (iii) True against a posteriori error in figures on five problems (function fitting, advection–diffusion, L-shaped Poisson, biharmonic with a point load, steady Allen–Cahn); "the a posteriori error estimator proved effective in all cases". No effectivity numbers.
6. **Dang, Wang, Jiang**, arXiv 2408.17225 (2024). https://arxiv.org/abs/2408.17225
   - (i) Yes. Eq. (3.6)–(3.7): ψ_j(x) = G_j(x) · ρ₂(W⁽¹⁾φ(x) + b⁽¹⁾) with W⁽¹⁾ = Hα and b⁽¹⁾ = −H ⊙ [u⁰_ρ(X_err)]ᵀ, i.e. ρ₂(H_j (u⁰(x) − u⁰(x_j))) times a Gaussian in x.
   - (ii) No. The residual or ‖∇u⁰‖ says where to add neurons; iteration stops on ‖u_new − u_old‖ (5.12). No error estimate, hence no check of one.
   - (iii) Four families of examples (Poisson in five cases, advection–reaction, Burgers, Allen–Cahn). The indicator is never compared with the true error as an estimate.

Summary of the six: output-dependent features in two (Dang et al.; Weng et al., one section), both local (centred at chosen points), both in a corrector. A self-check of the estimate in none. The estimate compared with the true error on at most seven problems, all by figure, with one number in total (Wang and Lai, 1.41e-3 against 1.43e-3).

### Forward-citation pass

Semantic Scholar citation lists for arXiv 2007.04433 (1 citing paper: Wright, arXiv 2301.13146), 2210.03426 (26) and 2203.17055 (30): 53 unique papers, filtered by title and abstract for reliability, trust, effectivity, failure, ill-conditioning. All of the following were seen as abstracts only; arXiv numbers are as returned by the citation index.

- arXiv 2611.39473 (Nov 2026), Green's-function surrogates for Robin–Helmholtz problems: a "per-query discrete residual–stability acceptance estimate"; accepts all 32 sampled non-resonant impedances and rejects near-boundary and corner-defective queries; dual-weighted-residual effectivity 1.0–1.3; "not rigorous continuous certificates". An accept/reject flag with a count, on one problem class.
- arXiv 2607.10333, physics residual as a "calibrated trust layer" for CFD surrogates: AUROC about 0.9 for the worst-decile cases, split-conformal coverage, three backbones, two datasets. Needs labelled calibration cases.
- arXiv 2610.15220, neural Galerkin for wave control: "a continuous accept-or-refine test"; bounds exceed the true error by 9–115×, 1.08–6.50× with truncation; certified in 1-D only.
- arXiv 2611.27347: held-out validation residuals select solver-design parameters, regularization included, for mesh-free solvers. Related to the `left` check.
- "Small Loss, Large Error", Computation 14(12):321, 2026, doi 10.3390/computation14120321: an exact low-loss wrong solution for Allen–Cahn; amplification e^{RT} "attained for the linearized problem"; 18 of 38 runs end at relative error 0.52. The residual not controlling the error, by instability rather than by a translation null direction.
- Others on certified or pointwise error for network solutions: arXiv 2607.03431 (pointwise intervals for mesh-based PINNs through an adjoint Green representation), 2611.31211 (certificate plus an independent checker), 2509.26122 (verification algorithms), 2611.27272 (one Newton step as correction, error bounded by the residual), Ernst and Urban, IMA J. Numer. Anal. 2024, doi 10.1093/imanum/drae011 ("very good quantitative effectivity"), 2305.10157, 2611.09038, 2601.19818, 2606.12050.
- None uses stability of the estimate under a change of truncation or regularization as the trust test. None reports a flag for a general residual-based estimator scored over tens of different PDEs.

### Classical names (three searches)

- **Quasi-optimality criterion** (Tikhonov and Glasko, 1960s **[mem]**): choose the regularization parameter, or the cut-off index, where successive regularized solutions differ least, ‖x_{k+1} − x_k‖ → min. This is the quantity `moved` measures, used there to *choose* the truncation, not to accept or refuse a result. Analysed for spectral cut-off (truncated SVD) by Bauer and Reiß, "Regularization independent of the noise level: an analysis of quasi-optimality", https://arxiv.org/abs/0710.1045 **[sum]**; generalized by Jin and Lorenz, https://arxiv.org/abs/1001.5346 **[sum]**; see also https://arxiv.org/abs/1709.09444 and https://arxiv.org/abs/1809.06108 **[listings]**. Known limits: heuristic (noise-level-free) rules cannot converge in the worst case (the Bakushinskii veto); "in some problems this rule fails"; one result says some local minimizer of the quasi-optimality function is always a good parameter (attributed by the search summary to Raus and Hämarik; not opened).
  - Consequence: an inverse-problems reviewer will read `moved` as the quasi-optimality functional turned into an acceptance threshold, and will ask for the conditions under which it is valid, since the functional is known to be fooled.
- **Discrete Picard condition** (Hansen 1990, https://www.doi.org/10.1007/BF01933214 ): the standard diagnostic for whether a truncated-SVD solution means anything. No source was found that uses it, or the sensitivity to the truncation index, as a pass/fail test attached to an error estimate.
- **Saturation assumption** (what every hierarchical or two-level estimator, `error_fit` included, rests on): Carstensen, Gallistl, Gedicke, "Justification of the saturation assumption", Numer. Math. 2016, https://link.springer.com/doi/10.1007/s00211-015-0769-7 **[sum]**: counterexamples on coarse meshes, and a computable "weak saturation test" with a definite outcome in O(1) operations, for P1 finite elements on Poisson. This is a published, computable test of when an estimator of this family can be believed; it is specific to that discretization. For goal functionals, https://arxiv.org/abs/2404.01738 **[sum]** says no general technique to verify saturation is known. Estimators that avoid the assumption: Nochetto, https://math.umd.edu/~rhn/papers/abstracts/saturation.html **[listing]**.
- No source was found for a defect-correction estimator with a reliability test that needs no exact solution.

### Effect on the verdicts in (c)

- **Truncation stability as a trust check: stands for neural PDE error estimates; weakened as a numerical idea.** None of the six papers and none of the 53 citing papers has it. The quantity itself is the classical quasi-optimality functional (Bauer and Reiß, arXiv 0710.1045), so the claim that survives is "a known quantity used as an acceptance test for a neural error estimate, with the link to a near-null direction of the linearized PDE", not a new diagnostic.
- **A trust flag validated on tens of problems: stands for a general residual-based estimator across different PDEs; weakened as an idea.** arXiv 2611.39473 has a per-query accept/reject test scored on 32 cases of one problem class; arXiv 2607.10333 has a calibrated trust signal across CFD cases (with labels); arXiv 2610.15220 an accept-or-refine test; Carstensen et al. 2016 a computable saturation test in finite elements. Neither verdict falls.
- **The core estimator is less new than the first pass said.** Aldirany et al. already solve the error equation by random-feature least squares to estimate the error's amplitude; Wang and Lai estimate the error's magnitude from the residual and check it once.
- **Output-dependent features:** confirmed in Dang et al. and Weng et al.; confirmed absent in Aldirany et al., Wang and Lai, Ainsworth and Dong and Krasowski et al. The verdict of the first pass is unchanged: published in correctors as local functions of u⁰(x) − u⁰(x_i); the global form tanh(w·s + v·u(s) + b) in an estimator was not found.

### Limits of this follow-up

- arXiv versions, not journal versions. Four of the six were read by section plus keyword scan, not line by line; a check described without any of the scanned words would have been missed.
- The citation pass used one index (53 papers); a larger index would list more. Citing papers were judged from abstracts.
- The quasi-optimality and saturation sources were seen as search summaries, not opened.
- The in-sample caveat of the first pass is untouched: the thresholds on `left` and `moved` were set on the 29 problems they are scored on.
