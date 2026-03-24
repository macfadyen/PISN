# CLAUDE.md — 2D Pair-Instability Supernovae with Rotation

## Development Practices for Claude Code

### Git Workflow
- Commit after completing each discrete unit of work (a new function, a passing test,
  a bug fix). Don't accumulate large uncommitted changes.
- Write descriptive commit messages in the imperative mood:
  "Implement WENO5-Z characteristic reconstruction for cylindrical coordinates"
- Include test results in commit messages when relevant.
- Always commit to a feature branch, never directly to main.
- Before starting work, run `git status` and create a branch if not on one.

### Documentation
- Add a docstring to every public function explaining: what it computes, what the
  arguments are (with units and types), what it returns, and any assumptions.
- When implementing an algorithm from a paper, cite the equation number:
  "Pair pressure following Timmes & Swesty 2000, Eq. 3.12"
- Update CHANGES.md after each session with a summary of what was implemented,
  test results, and known issues.
- Save numerical test outputs to data/test_results/ with descriptive filenames.

### Testing
- Write the test before or alongside the implementation.
- Every new function should have at least one test verifying correctness against an
  exact solution or known reference value.
- Run the relevant test suite after every change and fix regressions before committing.
- Convergence tests: always run at 3+ resolutions and report the measured rate.

### Code Style
- Julia code follows BlueStyle.
- Descriptive variable names: `density` not `d`, `velocity_r` not `u`.
  Exception: well-known symbols (ρ, cs, Δx, γ) are fine.
- Keep functions under 50 lines; factor into helpers if longer.
- Use Unicode in comments (∇, Δ, Σ) but ASCII in variable names.

### Session Protocol
- Read this file and the relevant Phase section before starting work.
- Run `git status` to check state.
- Run the test suite to confirm passing before making changes.
- At session end: commit all work, update CHANGES.md, run full tests, report results.
- If work is incomplete, leave TODO comments and note in CHANGES.md.

---

## Project Overview

Simulate pair-instability supernovae (PISNe) of rapidly rotating, chemically
homogeneous massive stars in 2D axisymmetric geometry using WENO5-Z finite volume
with characteristic reconstruction. Starting from 1D MESA rotating stellar models at
the onset of the pair instability, map to 2D (r,z) cylindrical coordinates and evolve
through the collapse, bounce, explosive nuclear burning, and early ejecta expansion.

**Primary science goal:** Determine whether rapid rotation produces asymmetric
explosions where equatorial material remains bound and falls back to form a black hole
in the pair-instability mass gap (~50–130 M☉). This directly addresses the LIGO/Virgo
detection of GW190521 (component mass ~85 M☉) and the question of whether the
pair-instability gap is truly empty for rotating stars.

**Secondary science goals:**
- Measure Rayleigh-Taylor mixing at composition interfaces (Si/O, O/He) with 5th-order
  accuracy — improving on all published 2D PISN simulations which use 2nd-order methods.
- Quantify the latitude-dependent Ni56 distribution from rotating PISNe — directly
  predicting viewing-angle-dependent light curves for JWST and Rubin/LSST.
- Determine whether equatorial fallback can form an accretion disk and potentially
  power a jet, producing a combined PISN + GRB transient.
- Map the pair-instability mass gap boundary as a function of rotation rate and
  metallicity for LIGO/Virgo population synthesis.

**No multi-D simulation of a rotating PISN exists in the literature.** All published 2D
and 3D PISN simulations (Chen+ 2011, Baranov+ 2013, Gilmer+ 2017, Chen+ 2023) use
non-rotating progenitors.

Development on Apple M3 Max (48 GB). Production on NVIDIA A100 GPUs. Julia with
KernelAbstractions.jl.

---

## 1. Numerical Method: WENO5-Z Finite Volume

### 1.1 Why WENO5-Z FV for This Problem

The PISN involves strong shocks (bounce shock, detonation front), contact
discontinuities (composition interfaces), and Rayleigh-Taylor instabilities — a
shock-dominated flow where a large fraction of the domain contains discontinuities at
any given time. DG-WENO would trigger the troubled-cell indicator in 30–50% of the
domain, falling back to WENO reconstruction and paying the DG overhead without the
DG benefit. Pure WENO5-Z FV gives the same shock-capturing quality everywhere with
lower cost per cell.

WENO5-Z is a major upgrade over the PPM (2nd-order) used in all published PISN
simulations (CASTRO, FLASH). The RT mixing at composition interfaces — the main
multi-D science output — is resolution-sensitive and the mixing extent has not converged
in any published simulation. WENO5-Z's 5th-order accuracy in smooth regions resolves
the RT fingers with fewer cells, potentially achieving convergence where 2nd-order
codes cannot at tractable resolution.

### 1.2 Characteristic Reconstruction

Essential for this problem. The composition interfaces are contact discontinuities
where density jumps but pressure is continuous. Component-wise WENO reconstruction
mixes the contact (density) wave with acoustic (pressure) waves, producing spurious
pressure oscillations that seed artificial RT modes. Characteristic reconstruction
keeps the waves separated, giving clean density interfaces from which physical RT
grows.

For the Euler equations with advected composition scalars in cylindrical coordinates,
the eigensystem is 4×4 for the hydro variables (ρ, v_r, v_z, P) with eigenvalues
(v_n - cs, v_n, v_n, v_n + cs) where v_n is the velocity normal to the interface.
The composition scalars (ξ_O, ξ_Si) are advected at the contact speed v_n and are
reconstructed in the contact characteristic field.

### 1.3 Time Integration

SSP-RK3 (Shu-Osher form). CFL condition:
```
Δt ≤ CFL × min(Δr, Δz) / max(|v_r| + cs, |v_z| + cs)
```
with CFL ~ 0.5. During the collapse phase, the infall velocities reach ~10⁹ cm/s and
cs ~ few × 10⁹ cm/s, giving Δt ~ 10⁻⁴ s on the finest grid level. Over the ~100 s
of the explosive phase, that's ~10⁶ timesteps — tractable on GPU.

### 1.4 Additional Scheme Features
- WENO-Z weights with ε = 10⁻⁴⁰.
- Positivity-preserving limiter on density (essential at the cavity-ejecta boundary
  where density contrasts reach 10⁶–10⁸).
- HLLC Riemann solver with general EOS sound speed (not ideal-gas γ).
- Primitive variable basis for reconstruction: (ρ, v_r, v_z, P, ξ_O, ξ_Si).

---

## 2. Governing Equations

### 2.1 Euler Equations in 2D Cylindrical (r, z) with Rotation

Axisymmetric geometry: the computational domain is the (r, z) half-plane with r ≥ 0.
The azimuthal velocity v_φ is evolved but ∂/∂φ = 0 (no azimuthal variation).

Conserved variables: U = (ρ, ρv_r, ρv_z, ρv_φ, E, ρξ_O, ρξ_Si)  — 7 components.

```
∂(rρ)/∂t + ∂(rρv_r)/∂r + ∂(rρv_z)/∂z = 0

∂(rρv_r)/∂t + ∂(r(ρv_r² + P))/∂r + ∂(rρv_rv_z)/∂z = P + ρv_φ² - rρ ∂Φ/∂r

∂(rρv_z)/∂t + ∂(rρv_rv_z)/∂r + ∂(r(ρv_z² + P))/∂z = -rρ ∂Φ/∂z

∂(rρv_φ)/∂t + ∂(rρv_rv_φ)/∂r + ∂(rρv_zv_φ)/∂z = -ρv_rv_φ

∂(rE)/∂t + ∂(r(E+P)v_r)/∂r + ∂(r(E+P)v_z)/∂z = -rρv·∇Φ + rQ_nuc

∂(rρξ_i)/∂t + ∂(rρξ_iv_r)/∂r + ∂(rρξ_iv_z)/∂z = rρξ̇_i
```

The factors of r implement the cylindrical geometry in conservation form. The
geometric source terms (P + ρv_φ²  in the r-momentum equation, -ρv_rv_φ in the
φ-momentum equation) arise from the curvilinear coordinate system. E = ρe + ½ρ(v_r²
+ v_z² + v_φ²) is the total energy density.

The v_φ equation conserves angular momentum: ρv_φ r is the specific angular momentum
per unit volume, and the equation ∂(rρv_φ)/∂t + ... = -ρv_rv_φ ensures that angular
momentum is transported correctly by the radial flow.

### 2.2 Axis Boundary Condition (r = 0)

At the symmetry axis r = 0: reflecting boundary with v_r → -v_r, v_φ → -v_φ, and
all scalar quantities (ρ, P, v_z, ξ_i) symmetric. The factors of r in the
conservation form naturally handle the coordinate singularity — all flux terms vanish
at r = 0 because the face area is zero.

Implementation: ghost cells at r < 0 are mirror images of the first interior cells
with appropriate sign flips on v_r and v_φ.

### 2.3 Equation of State: Ideal Gas + Radiation + Pairs

**Stage 1 (initial implementation):**

```
P = P_gas + P_rad + P_pairs

P_gas = ρ k_B T / (μ(ξ_O, ξ_Si, Y_e) m_p)
P_rad = a T⁴ / 3
P_pairs = (11/12) a T⁴ × f_pair(T)

f_pair(T) = x⁴ exp(-1/x) / (1 + x⁴ exp(-1/x))
x = T / T_me,   T_me = m_e c² / k_B ≈ 5.93 × 10⁹ K
```

The pair contribution is critical for PISNe — it is the physics that triggers the
instability by softening γ_eff below 4/3. The analytic pair approximation captures
the onset and strength of the instability to ~10–20% accuracy in the transition
region, which is sufficient for the explosion dynamics and RT mixing studies.

The effective adiabatic index:
```
γ_eff = d ln P / d ln ρ |_s
```
Must be computed from the full EOS (gas + radiation + pairs) at each cell. When
γ_eff drops below 4/3, the star is unstable. The code must evaluate γ_eff accurately
at all quadrature/cell-center points — this is the physics that drives the entire
problem.

Mean molecular weight: μ depends on composition (ξ_O, ξ_Si) and whether nucleons
are free or bound in alphas (see Stage 2).

Internal energy density:
```
ρe = (3/2) ρ k_B T / (μ m_p) + a T⁴ + e_pairs(T)
```

Temperature recovery: Newton iteration on e(T) with radiation-dominated initial guess.

**Stage 2 (add for outer core): NSE with alpha recombination.**

At T ≲ 5 × 10⁹ K (the outer oxygen core and helium layer), free nucleons recombine
into alpha particles. The Saha equation gives X_α(ρ, T) and the recombination
energy Q_α = 28.3 MeV acts as a thermostat. Same implementation as NDAF project §2.2
Stage 2.

**Stage 3 (production quality): Helmholtz EOS.**

For quantitative predictions of the PISN mass gap boundaries (where the result depends
on the exact competition between pair softening and nuclear energy release), the full
Helmholtz EOS with exact Fermi-Dirac pair equilibrium is needed. Wrap Timmes & Swesty
(2000) Fortran library in Julia.

### 2.4 Simplified Nuclear Burning

Two fuel species with Arrhenius-like rates (same framework as pre-collapse stellar
project):

```
Oxygen burning:   ξ_O  → Si-group   (q_O ≈ 5 × 10¹⁷ erg/g, T_a,O ≈ 2.4 × 10¹⁰ K)
Silicon burning:  ξ_Si → Fe/Ni-group (q_Si ≈ 1.9 × 10¹⁷ erg/g, T_a,Si ≈ 4.0 × 10¹⁰ K)
```

Burning rates:
```
τ_O(T) = τ_{O,0} × exp(T_{a,O} / T)
τ_Si(T) = τ_{Si,0} × exp(T_{a,Si} / T)
```

Energy source:
```
Q_nuc = ρ q_O ξ_O / τ_O(T) + ρ q_Si ξ_Si / τ_Si(T)
```

Operator-split exponential integrator (exact for fixed T, handles extreme stiffness):
```
ξ_O(t+Δt) = ξ_O(t) × exp(-Δt/τ_O)
ξ_Si(t+Δt) = ξ_Si(t) × exp(-Δt/τ_Si) + [source from O burning]
ΔE = ρ(q_O Δξ_O + q_Si Δξ_Si)
```

**Ni56 tracking:** The ash from silicon burning is identified as Ni56. Track the
Ni56 mass fraction X_Ni = 1 - ξ_O - ξ_Si (assuming the initial star is pure O/Si
in the core). The total Ni56 mass M_Ni = ∫ ρ X_Ni dV is a key diagnostic.

**Calibration:** Tune τ_{O,0} and τ_{Si,0} against the 1D MESA/KEPLER PISN model:
run the 1D equivalent on the same grid and verify that the total nuclear energy
release, Ni56 mass, and explosion energy match the 1D reference.

**Future upgrade: 19-isotope alpha-chain network.** For detailed nucleosynthesis
(predicting individual element yields), replace the 2-species burning with a minimal
alpha-chain: He4, C12, O16, Ne20, Mg24, Si28, S32, Ar36, Ca40, Ti44, Cr48, Fe52,
Ni56, plus n, p and a few iron-group isotopes. This is a well-defined upgrade that
uses the same operator-split framework but with a small ODE system (~19 equations)
solved locally at each cell per timestep.

### 2.5 Self-Gravity

The gravitational potential Φ satisfies Poisson's equation. In 2D axisymmetry,
decompose into monopole + multipole:

**Monopole (dominant):**
```
Φ_0(R) = -GM(R)/R    where R = √(r² + z²)
M(R) = 2π ∫∫_{r²+z²<R²} ρ r dr dz
```
Update M(R) at each timestep from the current density distribution. This is a 1D
integral (bin the mass in spherical shells from the 2D density field).

**Multipole corrections (for rotational oblateness and asymmetric ejecta):**
Expand in Legendre polynomials:
```
Φ(R, θ) = Σ_l Φ_l(R) P_l(cosθ)
```
where θ = arctan(r/z) is the polar angle. Each l-mode satisfies a 1D ODE in R:
```
(1/R²) d/dR(R² dΦ_l/dR) - l(l+1)/R² Φ_l = 4πG δρ_l(R)
```
Truncate at l_max = 8. The aspherical density from rotation and the RT instability
are captured by l = 2 (quadrupole from rotation), l = 4, 6 (higher moments from
RT fingers). Each ODE is a tridiagonal system solved independently per l — negligible
cost.

### 2.6 Boundary Conditions

**r = 0 (axis):** Reflecting (§2.2).

**r = r_max, z = ±z_max (outer boundaries):** Outflow (zero-gradient extrapolation).
The outer boundaries must be far enough that the ejecta don't reach them during the
simulation. For the early phase (~100 s), the fastest ejecta travel at ~3 × 10⁹ cm/s,
so r_max = z_max = 2 × 10¹¹ cm provides ample margin.

**z = 0 (equatorial plane, optional):** If the progenitor and perturbations are
symmetric about the equator, simulate only z > 0 with a reflecting boundary at z = 0.
This halves the computational cost. For studying equatorial fallback, the full domain
(-z_max < z < z_max) may be needed if the fallback is asymmetric above and below the
equator (unlikely for axisymmetric initial conditions, but worth checking).

---

## 3. Grid Strategy: Fixed Mesh Refinement

### 3.1 FMR Layout

Three nested levels with 4× refinement ratio in 2D cylindrical (r, z):

```
Level 0 (coarse):  0 ≤ r ≤ 2×10¹¹ cm, |z| ≤ 2×10¹¹ cm    Δx ≈ 5×10⁸ cm
                   ~800 × 800 cells

Level 1 (medium):  0 ≤ r ≤ 5×10¹⁰ cm, |z| ≤ 5×10¹⁰ cm    Δx ≈ 1.2×10⁸ cm
                   ~800 × 800 cells

Level 2 (fine):    0 ≤ r ≤ 1×10¹⁰ cm, |z| ≤ 1×10¹⁰ cm    Δx ≈ 3×10⁷ cm
                   ~667 × 667 cells
```

Total: ~2.5 million cells. Memory: ~2.5M × 7 vars × 8 bytes × 5 (RK + temps) ≈ 0.7
GB. Trivially fits on any GPU. Can increase to 4 levels or higher base resolution
without any memory concern.

The fine level resolution Δx = 3 × 10⁷ cm resolves:
- The oxygen core radius (~10⁹ cm) with ~33 cells across.
- RT finger widths (~10⁸ cm, comparable to the pressure scale height) with ~3 cells.
- The nuclear burning front (width set by burning timescale × infall speed) — this may
  be marginally resolved and should be checked in convergence studies.

For production runs at higher resolution:
```
Level 2 (fine):    Δx ≈ 10⁷ cm     ~2000 × 2000 cells
```
Total: ~5 million cells. Still trivial for A100.

### 3.2 Inter-Level Communication

Same as other FMR projects:
- Prolongation (coarse → fine ghost cells): 5th-order interpolation.
- Restriction (fine → coarse): conservative volume-weighted averaging.
- Flux correction at coarse-fine interfaces (Berger-Colella).
- Uniform time stepping (all levels at finest Δt).
- Place refinement boundaries in smooth regions of the initial profile (well outside
  the burning core, in the slowly varying outer envelope).

---

## 4. MESA Interface and Initial Conditions

### 4.1 MESA Progenitor Models

Run MESA with:
- CHE progenitors: M_ZAMS = 150, 200, 250 M☉ at Z = 10⁻³ Z☉ (low metallicity,
  weak winds, retains angular momentum).
- Rotation: v_rot/v_crit = 0, 0.3, 0.5, 0.7 (non-rotating for validation, then
  increasing rotation for the new science).
- Evolve through carbon and oxygen burning until the onset of the pair instability
  (γ_eff drops below 4/3 in the core, central temperature T_c ≈ 1.5–2 × 10⁹ K).
- Also obtain standard non-rotating KEPLER models (Heger & Woosley 2002) for direct
  comparison with Chen+ 2011 and Gilmer+ 2017.

Output: 1D profiles ρ(m), T(m), P(m), Ω(m), j(m), X_O(m), X_Si(m) as functions of
enclosed mass coordinate.

### 4.2 1D → 2D Mapping

1. **Non-rotating case:** map the spherically symmetric 1D profile onto the 2D (r,z)
   grid. Each cell at position (r,z) receives the 1D values at radius R = √(r²+z²).
   Set v_r = v_z = 0 (hydrostatic), v_φ = 0. Add random density perturbations
   (δρ/ρ ~ 10⁻³) to seed the RT instability.

2. **Rotating case:** compute the 2D oblate equilibrium using the Hachisu self-
   consistent field method:
   - Given the 1D entropy s(m) and composition X_i(m) from MESA (which are functions
     of enclosed mass), and the angular momentum distribution j(m), solve for the 2D
     density distribution ρ(r,z) that satisfies:
     ```
     ∇P/ρ = -∇Φ + Ω²(r) r ê_r
     ```
     where Ω = j/(r²) is the angular velocity at cylindrical radius r.
   - The isobaric surfaces are oblate; the density, temperature, and composition are
     constant on these surfaces (barotropic assumption).
   - Set v_r = v_z = 0, v_φ = Ω(r,z) × r.
   - Add perturbations as above.

3. **Composition mapping:** set ξ_O and ξ_Si from the MESA composition profile,
   mapped onto the oblate isobaric surfaces. In the oxygen core: ξ_O ≈ 1, ξ_Si ≈ 0.
   In the silicon layer (if present): ξ_O ≈ 0, ξ_Si ≈ 1. In the helium envelope:
   ξ_O = ξ_Si = 0 (no fuel — this material is inert bystander to the explosion).

4. **Conservation check:** verify that the mapped 2D model has the same total mass,
   total energy (gravitational + thermal + kinetic), and total angular momentum as
   the 1D MESA model. Any discrepancy indicates a mapping error.

---

## 5. Development Plan

### Phase 1: 2D Cylindrical WENO5-Z Hydro (Weeks 1–4)

**Goal:** Implement the WENO5-Z FV solver on a 2D cylindrical (r,z) grid with
characteristic reconstruction and verify on standard test problems.

Tasks:
- [ ] 1a. Implement the 2D cylindrical coordinate system: cell volumes (2πr Δr Δz),
      face areas (2πr Δz for r-faces, 2πr Δr for z-faces), and the geometric source
      terms (P + ρv_φ² for r-momentum, -ρv_rv_φ for φ-momentum).
- [ ] 1b. Implement WENO5-Z reconstruction in primitive variables (ρ, v_r, v_z, P)
      with ε = 10⁻⁴⁰.
- [ ] 1c. Implement characteristic reconstruction for the Euler equations:
      - Compute the Roe-averaged state at each interface.
      - Compute the 4×4 left and right eigenvectors (eigenvalues v_n ± cs, v_n, v_n).
      - Project stencil onto characteristics, apply WENO5-Z per characteristic field,
        project back.
      - Composition scalars reconstructed in the contact characteristic field.
- [ ] 1d. Implement adiabatic HLLC Riemann solver (Toro Ch. 10).
- [ ] 1e. Implement SSP-RK3 with CFL based on max(|v_r|+cs, |v_z|+cs).
- [ ] 1f. Implement axis boundary at r = 0 (reflecting with sign flips on v_r, v_φ).
- [ ] 1g. Implement positivity-preserving density limiter.
- [ ] 1h. GPU kernels via KernelAbstractions.jl.
- [ ] 1i. **Test: 1D Sod shock tube in r and z directions.** Verify exact solution
      match and 5th-order convergence on smooth advection.
- [ ] 1j. **Test: Sedov blast wave in 2D cylindrical.** Initialize a point explosion
      and verify spherical symmetry is maintained on the cylindrical grid. Compare
      shock position and post-shock profiles to the Sedov-Taylor analytic solution.
- [ ] 1k. **Test: Rayleigh-Taylor instability.** Two-layer setup with heavy fluid over
      light fluid under gravity. Initialize a single-mode sinusoidal perturbation.
      Verify the linear growth rate matches the analytic prediction (ω² = kg A where
      k is wavenumber, g is gravity, A is Atwood number). This is the core physics
      of the PISN problem and must be right.
- [ ] 1l. **Test: characteristic vs component-wise reconstruction on an advected
      contact discontinuity.** Advect a density jump at Mach 5 for 100 crossings.
      Measure spurious pressure oscillations with both methods. Characteristic should
      show orders-of-magnitude less pressure noise.
- [ ] 1m. **Test: rotating equilibrium.** Initialize a uniformly rotating polytrope
      in (r,z) and verify it remains in equilibrium for 10 dynamical times. Tests
      the v_φ equation and the geometric source terms.

**Exit criterion:** 5th-order convergence on smooth tests. Sedov blast spherically
symmetric. RT growth rate matches theory. Contact discontinuity clean with
characteristic WENO. Rotating polytrope stable. GPU kernels functional.

### Phase 2: EOS, Nuclear Burning, Self-Gravity (Weeks 5–8)

**Goal:** Add the pair-production EOS, simplified nuclear burning, and self-gravity.

Tasks:
- [ ] 2a. Implement Stage 1 EOS (§2.3): ideal gas + radiation + pairs. Write as a
      Julia module: `P(ρ,T,Ye)`, `e(ρ,T,Ye)`, `cs(ρ,T,Ye)`, `gamma_eff(ρ,T,Ye)`,
      `T_from_e(ρ,e,Ye)`. Validate against known limits.
- [ ] 2b. Implement general-EOS HLLC: replace ideal-gas γ with cs from the EOS table.
      The HLLC wave speed estimates use cs from both left and right states.
- [ ] 2c. Implement the simplified nuclear burning (§2.4): two fuel species,
      Arrhenius rates, operator-split exponential integrator.
- [ ] 2d. Implement self-gravity (§2.5): monopole from angle-averaged density +
      Legendre multipole expansion to l_max = 8.
- [ ] 2e. Implement FMR infrastructure (§3): 3 nested levels, prolongation,
      restriction, Berger-Colella flux correction. Same implementation as other
      FMR projects.
- [ ] 2f. **Test: hydrostatic polytrope with pair-production EOS.** Initialize a
      polytropic star in hydrostatic equilibrium using the full EOS (gas + radiation
      + pairs). Verify it remains in equilibrium for 10 dynamical times. This tests
      the EOS + gravity balance, which is critical because the pair instability is a
      departure from this equilibrium.
- [ ] 2g. **Test: pair instability onset.** Increase the central temperature of the
      polytrope above the pair threshold (~1.5 × 10⁹ K). The core should begin to
      contract (γ_eff < 4/3). Verify that the contraction rate agrees with the
      linear stability analysis prediction (growth rate ~ √(4/3 - γ_eff) × t_dyn⁻¹).
- [ ] 2h. **Test: 1D nuclear detonation.** Initialize a planar detonation in pure
      oxygen fuel. The detonation speed and post-detonation temperature should agree
      with the Chapman-Jouguet value. This tests the coupling of burning to hydro.
- [ ] 2i. **Calibration: 1D PISN.** Map a non-rotating 1D MESA/KEPLER PISN progenitor
      (e.g., He core mass 80 M☉) onto the 2D grid, suppress perturbations, and evolve
      in 1D-equivalent mode (single cell in the angular direction). Verify:
      - Maximum compression density and temperature match MESA/KEPLER.
      - Total nuclear energy release matches.
      - Ni56 mass matches.
      - Explosion energy matches.
      - Tune burning parameters if needed.

**Exit criterion:** Polytrope stable. Pair instability onset correct. Detonation speed
correct. 1D PISN matches published 1D results (Heger & Woosley 2002) to within 10%.

### Phase 3: Non-Rotating 2D PISN (Weeks 9–12)

**Goal:** Reproduce published non-rotating PISN results — the essential validation
before adding rotation.

Tasks:
- [ ] 3a. Map the non-rotating PISN progenitor (He80 or He100 model) onto the 2D
      (r,z) FMR grid. Add random density perturbations (δρ/ρ = 10⁻³) to seed RT.
- [ ] 3b. Evolve through collapse, bounce, and explosive burning (~100 s).
- [ ] 3c. **Compare to Chen+ 2011 and Gilmer+ 2017:**
      - Total explosion energy.
      - Total Ni56 mass.
      - RT mixing extent: how far do the Ni56 fingers penetrate into the oxygen layer?
        Measure as the mass fraction of Ni56 at various radii.
      - Morphology: compare 2D density snapshots to published figures.
- [ ] 3d. **Resolution convergence study.** Run at 3 resolutions on the fine level
      (Δx = 10⁸, 3×10⁷, 10⁷ cm). Measure the RT mixing extent at each resolution.
      If WENO5-Z shows convergence where the published PPM results don't, this is a
      key methods result.
- [ ] 3e. **Characteristic vs component-wise reconstruction comparison.** Run the
      same PISN model with both reconstruction types. Does characteristic reconstruction
      change the RT mixing? If so, the previous published results (all component-wise
      or simpler) may be affected by this numerical choice.
- [ ] 3f. Implement the MESA profile reader and the 1D → 2D mapping procedure (§4.2).
- [ ] 3g. Run multiple progenitor masses: He core = 65, 80, 100, 120, 130 M☉.
      Verify the transition from PISN (complete disruption) to PPISN (partial ejection)
      to direct collapse (black hole) matches the 1D predictions.

**Exit criterion:** Non-rotating PISN results agree with published work. RT mixing
characterized and converged (or convergence demonstrated at a coarser resolution than
published 2nd-order work). Multiple progenitor masses confirm the correct PISN/PPISN
boundary.

### Phase 4: Rotating PISN — The Science Run (Weeks 13–20)

**Goal:** First multi-D simulations of rotating PISNe. Determine whether rotation
produces equatorial fallback and BHs in the pair-instability mass gap.

Tasks:
- [ ] 4a. Map rotating CHE MESA progenitors onto the 2D grid using the oblate
      equilibrium mapping (§4.2). Start with M_ZAMS = 200 M☉, v/v_crit = 0.5
      (moderate rotation, clearly in the PISN mass range for non-rotating).
- [ ] 4b. Evolve through collapse and bounce. Monitor:
      - Maximum compression: is it reduced at the equator (centrifugal support)?
      - Peak temperature: does it vary with latitude?
      - Nuclear energy release: is it asymmetric (more at poles, less at equator)?
- [ ] 4c. **Track the bound/unbound boundary.** At each time, compute the Bernoulli
      parameter for each cell:
      ```
      Be = ½(v_r² + v_z² + v_φ²) + e + P/ρ + Φ
      ```
      Material with Be > 0 is unbound (will escape to infinity). Material with Be < 0
      is bound (will fall back). Map the bound/unbound regions as a function of
      latitude and time.
- [ ] 4d. **Measure the fallback mass.** Integrate the mass of bound material:
      M_fallback = ∫_{Be<0} ρ dV. This is the BH mass if all bound material accretes.
      Track M_fallback(t) — it should grow as the equatorial material that initially
      received insufficient energy decelerates and turns around.
- [ ] 4e. **Measure the fallback angular momentum.** For the bound material, compute
      the specific angular momentum j_fallback = ∫_{Be<0} ρ v_φ r dV / M_fallback.
      This determines whether the fallback forms a disk (if j_fallback > j_ISCO for the
      resulting BH) or plunges directly in.
- [ ] 4f. **Circularization analysis.** Using j_fallback and M_fallback, compute:
      - The BH mass: M_BH ≈ M_fallback (assuming all bound mass accretes).
      - The BH spin: a* from the accreted angular momentum.
      - The circularization radius: r_circ = j²/(GM_BH).
      - Whether a disk forms: r_circ > r_ISCO(a*)?
      If a disk forms, this is a potential GRB/transient source.
- [ ] 4g. **Rotation rate survey.** Run at v/v_crit = 0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7
      for a fixed progenitor mass (e.g., He core 100 M☉). For each:
      - Measure M_fallback(v/v_crit): this maps the mass gap boundary vs rotation.
      - Measure M_Ni56 in the unbound ejecta: this predicts the PISN luminosity.
      - Measure the ejecta asymmetry: is the explosion jet-like (polar-dominated)?
- [ ] 4h. **Progenitor mass survey.** For fixed v/v_crit = 0.5, run He core masses
      from 60 to 140 M☉ in steps of 10 M☉. Map the fate diagram:
      - Complete disruption (PISN, no remnant).
      - Partial disruption (polar ejecta + equatorial fallback → BH in mass gap).
      - Pulsational pair instability (multiple bounces, shell ejections).
      - Direct collapse (no explosion, BH forms).
      The boundaries between these regions as a function of (M_He, v/v_crit) are the
      headline result: the rotating pair-instability mass gap.
- [ ] 4i. **Ni56 angular distribution.** For the partially disrupted models, measure
      the Ni56 mass as a function of polar angle. If Ni56 is concentrated near the
      poles (where burning was strongest), the PISN light curve depends on viewing
      angle — equatorial observers see a dimmer, faster-declining transient; polar
      observers see a brighter, Ni56-powered light curve. This is a prediction for
      JWST and Rubin/LSST.
- [ ] 4j. **Resolution and convergence study.** Run the fiducial rotating model at 3
      resolutions. Confirm that M_fallback, M_Ni56, and the bound/unbound boundary
      are converged. This is critical for the credibility of the mass gap predictions.

**Exit criterion:** M_fallback measured as a function of rotation rate and progenitor
mass. Mass gap boundary mapped. Disk formation potential assessed. Convergence
demonstrated. These results constitute a major paper directly impacting LIGO/Virgo
population synthesis.

### Phase 5: Fallback Dynamics and Disk Formation (Weeks 21–26)

**Goal:** Follow the equatorial fallback to assess disk formation and potential
electromagnetic counterparts.

Tasks:
- [ ] 5a. Continue selected rotating PISN models beyond the initial explosion phase,
      following the bound equatorial material as it decelerates, turns around, and
      falls back toward the center. This requires extending the simulation time to
      ~1000 s (the free-fall time from the outer core).
- [ ] 5b. **Track disk formation.** As the fallback material circularizes, monitor
      the density and angular momentum distribution near the center. If a rotationally
      supported torus forms, measure its mass, radius, and angular momentum.
- [ ] 5c. **Connect to NDAF project.** If a disk forms with M_disk > 0.01 M☉ and
      ṁ > 10⁻³ M☉/s, the disk is a neutrino-cooled accretion flow. Extract the disk
      parameters (mass, angular momentum, BH mass and spin) and hand off to the NDAF
      code (CLAUDE_NDAF.md) for detailed disk evolution and jet launching simulation.
- [ ] 5d. **Predict the electromagnetic signature.** The rotating PISN produces:
      - A PISN light curve from the polar Ni56-rich ejecta (bright, long-lived).
      - Potentially a jet/GRB from the equatorial disk (if BZ operates).
      - A combined signature: a superluminous SN followed by (or coincident with) a
        GRB-like transient. Predict the relative timing, luminosity, and spectrum.
- [ ] 5e. **Gravitational wave signature.** The asymmetric bounce and explosion produce
      GWs. Compute the quadrupole GW strain:
      ```
      h_+ ∝ d²I_{ij}/dt²
      ```
      where I_{ij} is the mass quadrupole moment. The GW signal from a PISN bounce
      is a burst at ~1 Hz (relevant for LISA and deciHz detectors like DECIGO).
      If the fallback produces a BH, the subsequent ringdown is a separate GW signal.

---

## 6. Key Diagnostics

### Explosion Properties
- Explosion energy: E_exp = ∫_{Be>0} (½ρv² + ρe + P - ρΦ) dV
- Ni56 mass: M_Ni = ∫ ρ X_Ni dV (total and as a function of polar angle)
- Ejecta mass: M_ej = ∫_{Be>0} ρ dV
- Maximum ejecta velocity: v_max = max(|v|) over unbound material
- Kinetic energy of ejecta: E_kin = ∫_{Be>0} ½ρv² dV

### Fallback and Remnant
- Fallback mass: M_fb(t) = ∫_{Be<0} ρ dV
- Fallback angular momentum: J_fb(t) = ∫_{Be<0} ρ v_φ r dV
- Predicted BH mass: M_BH ≈ M_fb (asymptotic)
- Predicted BH spin: a* from J_fb / (GM_BH²/c)
- Circularization radius: r_circ = j_fb² / (GM_BH)
- Disk formation criterion: r_circ > r_ISCO(a*)

### RT Mixing
- Mixing extent: radial penetration depth of Ni56 into the O layer
- Mixing fraction: fraction of Ni56 mass mixed beyond original Si/O interface
- RT finger spectrum: Fourier decomposition of the contact surface in angle

### Angular Dependence
- Ni56 mass per steradian: dM_Ni/dΩ(θ)
- Ejecta velocity per steradian: v_ej(θ)
- Energy per steradian: dE/dΩ(θ)

### Convergence Metrics
- M_Ni at 3+ resolutions (should converge)
- M_fb at 3+ resolutions (should converge)
- RT mixing extent at 3+ resolutions (test of WENO5 vs PPM convergence)

---

## 7. Reference Literature

Pair-instability supernova theory:
- Barkat, Rakavy & Sack (1967): original pair instability prediction.
- Heger & Woosley (2002): PISN progenitor evolution and mass ranges.
- Woosley (2017): pulsational pair-instability supernovae.
- Woosley, Blinnikov & Heger (2007): PPISN models and shell collisions.

Published multi-D PISN simulations:
- Chen, Heger & Almgren (2011): first 2D PISN with CASTRO.
- Joggerst & Whalen (2011): 2D PISN mixing with CASTRO.
- Baranov et al. (2013): 2D PISN with PPML.
- Gilmer et al. (2017): first 3D PISN with FLASH.
- Chen et al. (2023): first 3D radiation-hydro PPISN with CASTRO.

PISN observables:
- Kasen, Woosley & Heger (2011): PISN light curves.
- Dessart et al. (2013): PISN radiative properties and spectra.
- Kozyreva et al. (2017): fast-evolving PISN light curves.

CHE progenitors:
- Yoon, Langer & Norman (2006): CHE channel.
- Marchant et al. (2016): CHE binary channel for BH mergers.
- Aguilera-Dena et al. (2018): pre-SN structure of CHE stars.

LIGO/Virgo mass gap:
- Abbott et al. (2020): GW190521, BH in the mass gap.
- Farmer et al. (2019): PISN mass gap boundaries.
- Woosley & Heger (2021): updated mass gap with rotation.

EOS and nuclear physics:
- Timmes & Swesty (2000): Helmholtz EOS.
- Fowler & Hoyle (1964): pair production in stellar cores.

Numerical methods:
- Jiang & Shu (1996): WENO5 reconstruction.
- Borges et al. (2008): WENO-Z weights.
- Toro (2009): Riemann solvers (HLLC).
- Berger & Colella (1989): block-structured AMR / flux correction.

---

## 8. Timeline Summary

```
Phase 1: 2D cylindrical WENO5-Z hydro + verification   Weeks 1–4
Phase 2: EOS + nuclear burning + self-gravity            Weeks 5–8
Phase 3: Non-rotating 2D PISN (validation)               Weeks 9–12
Phase 4: Rotating PISN — mass gap science                Weeks 13–20
Phase 5: Fallback dynamics + disk formation              Weeks 21–26
```

First validation result (non-rotating PISN matching literature): ~12 weeks.
First new science (rotating PISN mass gap): ~20 weeks.
Full fallback + disk formation analysis: ~26 weeks.

---

## 9. Project Structure

```
pisn/
├── CLAUDE.md                  # This file (project plan + Claude Code instructions)
├── CHANGES.md                 # Session-by-session development log
├── Project.toml               # Julia project dependencies
├── src/
│   ├── PISN.jl                # Main module
│   ├── weno.jl                # WENO5-Z reconstruction (characteristic + primitive)
│   ├── riemann.jl             # HLLC Riemann solver (general EOS)
│   ├── rk3.jl                 # SSP-RK3 time integration
│   ├── eos.jl                 # Staged EOS (gas + radiation + pairs + NSE)
│   ├── burning.jl             # Nuclear burning (2-species Arrhenius)
│   ├── gravity.jl             # Self-gravity (monopole + multipole)
│   ├── grid.jl                # 2D cylindrical grid + FMR infrastructure
│   ├── boundary.jl            # Boundary conditions (axis, outflow, reflecting)
│   ├── diagnostics.jl         # Output, analysis, Bernoulli parameter
│   ├── initial_conditions.jl  # MESA reader, 1D→2D mapping, oblate equilibrium
│   └── gpu_kernels.jl         # KernelAbstractions.jl GPU kernels
├── test/
│   ├── runtests.jl            # Test runner
│   ├── test_weno.jl           # WENO5-Z convergence tests
│   ├── test_riemann.jl        # Riemann solver tests (Sod, etc.)
│   ├── test_sedov.jl          # 2D Sedov blast wave
│   ├── test_rt.jl             # RT instability growth rate
│   ├── test_eos.jl            # EOS validation (limits, pair threshold)
│   ├── test_burning.jl        # Nuclear detonation test
│   ├── test_gravity.jl        # Polytrope stability
│   └── test_1d_pisn.jl        # 1D PISN calibration vs MESA/KEPLER
├── scripts/
│   ├── run_pisn.jl            # Production run launcher
│   ├── plot_snapshots.jl      # 2D density/composition snapshots
│   ├── plot_diagnostics.jl    # Time series plots (E_exp, M_Ni, M_fb)
│   └── convergence_study.jl   # Multi-resolution convergence analysis
└── data/
    ├── mesa_profiles/         # MESA progenitor models
    ├── test_results/          # Saved test outputs with timestamps
    └── runs/                  # Production run output (HDF5 snapshots)
```

---

*Last updated: 2026-03-20*
