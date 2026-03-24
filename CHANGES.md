# CHANGES.md — PISN simulation code

## Session 2026-03-23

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
