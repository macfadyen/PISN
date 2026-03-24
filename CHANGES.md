# CHANGES.md — PISN simulation code

## Session 2026-03-23 (continued — Phase 2f/2g + Phase 3 prep)

### Implemented: Phase 1 scaffolding — 2D cylindrical WENO5-Z hydro

**Summary:** Built the complete Phase 1 framework for the PISN solver. All
major components are implemented; test suite is written.

### Components implemented:

**`src/eos.jl`** — Stage 1 EOS (ideal gas + radiation + e⁺e⁻ pairs):
- `mean_mol_weight(xi_O, xi_Si)`: fully ionized O/Si/He mixture
- `pair_fraction(T)`: Fowler-Hoyle analytic approximation (CLAUDE_PISN.md Eq. 2.3)
- `pressure(ρ, T, xi_O, xi_Si)`: P = P_gas + P_rad + P_pairs
- `internal_energy_density(ρ, T, xi_O, xi_Si)`: ρe including pair contribution
- `sound_speed(ρ, T, ...)`, `gamma_eff(ρ, T, ...)`: thermodynamic derivatives
- `temperature_from_energy(ρ, ρe, ...)`: Newton iteration, tol=1e-10
- `ideal_prim_to_cons`, `ideal_cons_to_prim`: ideal-gas wrappers for tests

**`src/weno5z.jl`** — WENO5-Z scalar reconstruction (Borges et al. 2008):
- `weno5z_left`, `weno5z_right`: 5th-order biased reconstructions, ε=1e-40
- `wenoz_weights`: τ5 global smoothness indicator
- `linrec5_left`, `linrec5_right`: 5th-order linear (smooth flows)

**`src/characteristic.jl`** — Characteristic reconstruction for 4×4 Euler:
- `project_to_char(δρ, δv_n, δv_t, δP, ρ, cs)`: primitive → characteristic
- `project_from_char(w₁..w₄, ρ, cs)`: characteristic → primitive
- `roe_average_cs(cs_L, cs_R, ρ_L, ρ_R)`: Roe-averaged state
- `char_weno5z_r`, `char_weno5z_z`: full characteristic WENO5-Z reconstruction
  (v_φ, ξ_O, ξ_Si advected in contact field)

**`src/riemann.jl`** — HLLC Riemann solvers (Toro 2009, §10.4):
- `hllc_flux_r`, `hllc_flux_z`: 7-component HLLC flux for both directions
- `ideal_hllc_flux_r`, `ideal_hllc_flux_z`: ideal-gas sound speed wrappers

**`src/geometry.jl`** — Grid and cylindrical geometry:
- `CylGrid`: grid struct with r, z coordinates and face positions
- `interior_range`: index ranges for interior cells
- `geom_source`: cylindrical source terms (P + ρv_φ²)/r, -ρv_rv_φ/r
- `cfl_dt`: CFL-limited timestep, ideal gas
- `apply_floors!`: density/pressure positivity limiter

**`src/gpu_kernels.jl`** — KernelAbstractions GPU-portable kernels:
- Ghost fill: axis (r=0, reflecting), outflow (r_max, z_max), equatorial reflect
- `_flux_r_ka!`, `_flux_z_ka!`: WENO5-Z + HLLC per interface
- `_rhs_ka!`: flux divergence with cylindrical r-weighting + geometric sources
- `_apply_floors_ka!`: GPU floor kernel
- `compute_rhs!`: high-level RHS dispatch (backend-agnostic)
- Workgroup: (16,16) = 256 threads (tuned for A100)

**`src/rk3.jl`** — SSP-RK3 time integration (Shu-Osher form):
- `BoundarySpec`: axis, outflow, equatorial-reflect boundary conditions
- `fill_ghosts!`: dispatch all 4 face ghost fills
- `rk3_step!`: one SSP-RK3 step with ghost fill + RHS + floor at each stage
- `allocate_work_buffers`: U1, U2, dU, Fr, Fz for RK stages
- `evolve!`: integrate to t_end with adaptive CFL timestepping + optional output

**`src/initial_conditions.jl`** — Phase 1 test ICs:
- `sod_r_ic`, `sod_z_ic`: 1D Sod shock tube along r or z
- `sedov_ic`: Sedov-Taylor blast wave (energy deposit at origin)
- `rt_ic`: Rayleigh-Taylor two-layer setup with single-mode perturbation
- `rotating_polytrope_ic`: Lane-Emden n=3/2 polytrope with solid-body rotation
- `smooth_advect_ic`, `smooth_advect_exact`: smooth 2D advection + exact solution

**`src/io.jl`** — HDF5 snapshot I/O:
- `write_snapshot`: writes ρ, v_r, v_z, v_φ, P, E, ξ_O, ξ_Si to HDF5
- `read_snapshot`: reads snapshots back
- `diagnostics`: mass, E_kin, E_int, J_tot, ρ_max, P_max

**`src/gravity.jl`** — Self-gravity stub (Phase 2):
- `GravityState`: φ, g_r, g_z arrays (zeroed)
- `update_gravity!`: no-op in Phase 1

### Test suite: `test/`
- `test_eos.jl`: 8 tests covering EOS limits, temperature recovery, γ_eff
- `test_weno5z.jl`: 5 tests including 5th-order convergence, round-trip characteristic
- `test_riemann.jl`: 4 tests (consistency, supersonic limit, contact wave)
- `test_sod.jl`: Sod shock tube L1 error + convergence on rarefaction fan

### Known issues / TODO for next session:
- [ ] Run test suite and fix any Julia syntax errors (not yet executed)
- [ ] Add `Adapt.jl` calls in `compute_rhs!` for GPU array type transfer of `r_face`
- [ ] Implement `cfl_dt` on GPU (currently requires Array transfer; use KA reduce)
- [ ] Test the Sedov blast, RT instability, and rotating polytrope ICs
- [ ] Phase 1k (RT instability): add gravitational forcing to the RHS kernel
- [ ] Phase 1m (rotating equilibrium): needs centrifugal balance in IC
- [ ] Characteristic reconstruction: `char_weno5z_r/z` use MVector, needs StaticArrays import
- [ ] FMR infrastructure: Phase 2e

### Architecture notes:
- Array layout: `U[q, i, j]` with q=1..7, follows convention of other sandbox projects
- Ghost cells: NG=3 on all sides (WENO5 requires 3)
- Axis at r=0: reflecting BC with v_r → -v_r, v_φ → -v_φ (CLAUDE_PISN.md §2.2)
- Both ideal-gas (Phase 1 tests) and Stage 1 pair EOS (Phase 2) are implemented

---

## Session 2026-03-23 (Phase 2 integration + Phase 2f/2g tests + Phase 3 prep)

### Summary
Completed full Phase 2 solver integration (primitives, burning, gravity), wrote all
Phase 2 tests (primitives, burning, gravity, hydrostatic), discovered and documented
the Stage 1 EOS γ_eff limitation, added the analytic PISN IC and explosion diagnostics,
and wrote the non-rotating PISN run script. Test suite: **165/165 pass** (84 Phase 1 +
81 Phase 2).

### Components implemented / updated:

**`src/primitives.jl`** — Primitive variable cache (NQW=9):
- `cons_to_prim_scalar`: ideal-gas or Stage 1 EOS branch (gamma≤0)
- `update_primitives!`: fills W(ρ, vr, vz, vphi, P, ξO, ξSi, cs, T) for full grid
- `allocate_primitives`: allocates NQW-array matching backend of U

**`src/nuclear_burning.jl`** — 2-species Arrhenius burning (O→Si→Ni):
- `BurningParams{F}`: activation temperatures, timescale prefactors, q-values
- `burn_cell`: per-cell exponential integrator (exact for fixed T)
- `burn_step!`: operator-split over full interior grid
- `burning_diagnostics`: total nuclear energy rate, Ni56 mass, fuel remaining
- Bug fixed: BurningParams keyword defaults used `F(...)` before F was in scope;
  changed to `::Real` with conversion in body.

**`src/gravity.jl`** — Monopole + l=0..8 Legendre multipole self-gravity:
- `GravityState`: φ, g_r, g_z, shell-mass arrays; Thomas-algorithm tri-diagonal solver
- `update_gravity!`: bins mass into spherical shells; solves Poisson per l-mode
- `apply_gravity_source!`: adds -ρ∇Φ source to momentum and energy equations
- Fix: removed `using LinearAlgebra` (unused; caused precompilation failure).

**`src/gpu_kernels.jl`** — Updated to use primitive cache W:
- `_flux_r_ka!`, `_flux_z_ka!`: reconstruct all 9 primitives from W; branch on
  gamma sign for EOS-consistent interface energy reconstruction
- `_rhs_ka!`: reads P from W[5] for source terms
- `compute_rhs!(dU, U, W, Fr, Fz, grid, gamma)`: new W argument

**`src/rk3.jl`** — Updated for W, burning, gravity:
- `rk3_step!`: calls `update_primitives!(W)` before each of 3 RK sub-stages;
  gravity frozen at Uⁿ across all sub-stages; burning operator-split after RK3
- `allocate_work_buffers`: returns 6 buffers (U1, U2, dU, Fr, Fz, W)
- `evolve!`: accepts `bp` and `grav` kwargs; `output_fn(U, t, step)` callback

**`src/initial_conditions.jl`** — Added `pisn_analytic_ic` (Phase 3):
- n=3 Lane-Emden polytrope (ξ₁=6.8968, θ'(ξ₁)=-0.04243) solved with embedded RK4
- ρ(R) = ρ_c × θ(ξ)³,  T(R) = T_c × θ(ξ)  (radiation-dominated)
- E from Stage 1 EOS; O-core (ξ_O=0.9) + He-envelope composition
- ρ_c from mass normalization: M_He = 4π ρ_c α³ ξ₁² |θ'(ξ₁)|
- Deterministic RT perturbations (δρ/ρ ~ 10⁻³) without Random stdlib

**`src/io.jl`** — Added `explosion_diagnostics` (Phase 4 diagnostic):
- Bernoulli parameter: Be = ½v² + ε + P/ρ + Φ per cell
- Be>0 → unbound ejecta (M_ej, E_exp, M_Ni); Be<0 → bound fallback (M_fb, J_fb)
- Circularization radius r_circ = (J_fb/M_fb)² / (G M_fb)

**`scripts/run_pisn_nr.jl`** — Non-rotating PISN run script (Phase 3):
- Configures 2D grid (default 128×128, dr=dz=1.5625×10⁹ cm → r_max≈2×10¹¹ cm)
- Half-plane domain (z≥0) with equatorial reflecting BC at z=0
- Stage 1 EOS + burning + gravity; writes HDF5 snapshots every N steps
- Final summary: M_ej, M_fb, E_exp, M_Ni, r_circ

### Tests:

**`test/test_primitives.jl`** (20 tests):
- cons_to_prim round-trip for ideal gas and Stage 1 EOS
- update_primitives! grid fill; cs > 0 everywhere

**`test/test_burning.jl`** (26 tests):
- No burning below T_floor; O-depletion; energy conservation identity
- Full detonation; Ni56 ≥ 0; burn_step! on CPU grid; burning_diagnostics

**`test/test_gravity.jl`** (17 tests):
- Allocation; zero density → zero potential; monopole 1/R accuracy ~10%
- FD gradient consistency; apply_gravity_source! only touches dU[2,3,5]

**`test/test_hydrostatic.jl`** (18 tests):
- γ_eff within 2% of 4/3 at T=10¹⁰ K (pair-dominated); ≈5/3 at T=10⁷ K
- γ_eff monotonically decreasing with T at fixed ρ
- pisn_analytic_ic: ρ>0, E>0 everywhere; T recovered within 2% at center
- Composition structure: O-core vs He-envelope
- Mass integral within 30% of M_He on coarse 32×32 grid
- explosion_diagnostics: unbound material with high KE; finite/non-negative values

### Key discovery — Stage 1 EOS γ_eff limitation:
The analytic pair approximation (P_pairs = e_pairs/3, treating e⁺e⁻ pairs as
ultra-relativistic radiation) means γ_eff ≥ 4/3 always. True softening below 4/3
requires the full Helmholtz EOS (Stage 3, Timmes & Swesty 2000). Tests document this
explicitly with a comment. The actual pair instability onset in the simulations will
not trigger until Stage 3 is implemented.

### Test results:
```
PISN Phase 1 test suite:  84/84  PASS
PISN Phase 2 test suite:  81/81  PASS
Total: 165/165
```

### Known issues / TODO:
- [ ] Phase 2e: FMR 3-level 4× refinement with Berger-Colella flux correction
- [ ] Stage 2 EOS: NSE + alpha recombination (for outer core, T ≲ 5×10⁹ K)
- [ ] Stage 3 EOS: Helmholtz EOS (Timmes & Swesty 2000) for production runs
- [ ] Phase 3: Run pisn_nr on 256×256 grid; compare to Chen+2011, Gilmer+2017
- [ ] MESA profile reader and 1D→2D mapping (Phase 3f)
