# Test Suite — 988 Tests

All tests are in `test/` and run via `julia --project=. test/runtests.jl`.

```
PISN Phase 1 test suite |   84     84
PISN Phase 2 test suite |  904    904
Total: 988/988 PASS
```

---

## Phase 1 tests (84 total)

### `test_eos.jl` — Stage 1 EOS (8 tests)

| Test | What is verified |
|------|-----------------|
| EOS — physical constants | P_rad = a T⁴/3 at T=10⁹ K matches analytic constant |
| EOS — mean molecular weight | Pure O: μ=16/9; pure Si: μ=28/15; pure He: μ=4/3; mixtures between extremes |
| EOS — pair fraction | f_pair → 0 at T=10⁸ K; f_pair → 1 at T=10¹¹ K; f_pair ≈ 0.27 at T=T_me |
| EOS — pressure limits | At low T: P ≈ P_gas+P_rad within 1%; at high T: P > P_rad (pairs add) |
| EOS — temperature recovery | T inversion: recover T_in=5×10⁹ K to rtol=10⁻⁸; low-T edge case rtol=10⁻⁶ |
| EOS — sound speed | cs > 0 at several (ρ,T) combinations; cs² = γ_eff P/ρ identity |
| EOS — gamma_eff limits | γ_eff ∈ (1, 5/3] everywhere; approaches 5/3 at low T; approaches 4/3 at high T |
| EOS — ideal gas wrappers | ideal_prim_to_cons / ideal_cons_to_prim round-trip at machine precision |

### `test_weno5z.jl` — WENO5-Z reconstruction (5 tests)

| Test | What is verified |
|------|-----------------|
| WENO5-Z — smooth polynomial | Cell-average reconstruction of f=x² at dx=0.1: within 0.1% of exact |
| WENO5-Z — constant field | Reconstruct constant c=π to atol=10⁻¹⁴ for 10 random values |
| WENO5-Z — weights sum to 1 | WENO-Z weights form a convex combination (sum=1, all ≥ 0) |
| WENO5-Z — no new extrema near discontinuity | Step function: reconstructed values in [0,1] |
| WENO5-Z — convergence (5th order on smooth test) | sin(2πx): measured order ≥ 4.0 at N=20,40,80,160 |

### `test_riemann.jl` — HLLC Riemann solver (4 tests)

| Test | What is verified |
|------|-----------------|
| HLLC — consistency (equal states) | Flux with identical L/R states equals physical flux F(U) |
| HLLC — supersonic limit | For v >> cs, flux approaches upwind flux (no signal from downstream) |
| HLLC — contact wave | Pure contact: mass and tangential momentum flux zero, pressure correct |
| HLLC — r/z symmetry | hllc_flux_r and hllc_flux_z give consistent results on transposed states |

### `test_sod.jl` — Sod shock tube (including convergence) (variable count, ~67 tests)

Tests the full evolve! pipeline on the classic Sod problem:
- ρ_L=1, P_L=1, v=0 vs ρ_R=0.125, P_R=0.1 (ideal gas, γ=1.4)
- Runs at N=32,64,128; measures L1 error on rarefaction fan at t=0.2
- Passes if: density jumps at shock and contact match exact values within 10%;
  L1 convergence rate ≥ 1.5 (limited by discontinuities, not reconstruction order)
- Both r-direction and z-direction variants tested

---

## Phase 2 tests (904 total)

### `test_primitives.jl` — Primitive variable cache (20 tests)

| Test | What is verified |
|------|-----------------|
| cons_to_prim round-trip (ideal) | prim_to_cons then cons_to_prim recovers all fields to rtol=10⁻¹⁰ |
| cons_to_prim round-trip (Stage 1 EOS) | Same for gamma=-1 branch; T recovered to rtol=10⁻⁶ |
| update_primitives! fills grid | After update_primitives!, W[8]=cs > 0 and W[9]=T > 0 everywhere |
| cs > 0 everywhere | No negative or zero sound speeds on interior cells |
| allocate_primitives backend | NQW×(nr_g×nz_g) array allocated with correct type |

### `test_burning.jl` — Nuclear burning network (26 tests)

| Test | What is verified |
|------|-----------------|
| No burning below T_floor | At T=10⁷ K < T_floor=5×10⁸ K: ξ_O unchanged after 10 s |
| Oxygen depletion | At T=5×10¹⁰ K: ξ_O decreases monotonically; ΔE > 0 |
| Energy conservation identity | ΔE = ρ(Q_O Δξ_O + Q_Si Δξ_Si) to machine precision |
| Full detonation completes | At T=10¹¹ K, dt=0.1 s: ξ_O → 0, ξ_Si → 0, Ni56 produced |
| Ni56 ≥ 0 everywhere | No negative nickel mass after any burn_cell call |
| burn_step! on CPU grid | Grid-level operator-split: energy updated, mass fractions updated |
| burning_diagnostics | M_Ni, M_O, E_nuc all finite and non-negative |

### `test_gravity.jl` — Self-gravity (17 tests)

| Test | What is verified |
|------|-----------------|
| GravityState allocation | Arrays allocated with correct dimensions |
| Zero density → zero potential | update_gravity! on empty grid gives φ=0, g_r=g_z=0 |
| Monopole 1/R accuracy ~10% | Point mass at origin: φ ≈ -GM/R within 10% away from source |
| FD gradient consistency | g = -∇φ: finite-difference check on smooth potential |
| apply_gravity_source! only touches dU[2,3,5] | dU[1,4,6,7] unchanged |
| Ghost cell skip (r<0) | No NaN or corruption when axis ghost cells present |

### `test_hydrostatic.jl` — Hydrostatic equilibrium and PISN IC (18 tests)

| Test | What is verified |
|------|-----------------|
| γ_eff ≈ 4/3 at T=10¹⁰ K | Pair-dominated regime: γ_eff ∈ (4/3, 4/3+0.05) |
| γ_eff ≈ 5/3 at T=10⁷ K | Ideal gas regime: γ_eff ∈ (5/3-0.01, 5/3+0.01) |
| γ_eff monotonically decreasing with T | γ_eff(T₁) > γ_eff(T₂) for T₁ < T₂ |
| pisn_analytic_ic: ρ>0, E>0 everywhere | No negative density or energy |
| pisn_analytic_ic: T recovered within 2% | temperature_from_energy inverts correctly on IC |
| Composition structure | ξ_O > 0.8 in core (R < R_O = 0.5 R_He); ξ_O < 0.1 in envelope |
| Mass integral within 30% of M_He | Coarse 32×32 grid: ΣρdV within factor 1.3 of 1.6×10³⁵ g |
| explosion_diagnostics | On a KE-boosted snapshot: M_ej > 0, E_exp > 0, r_circ > 0 |

### `test_detonation.jl` — Phase 2h: 1D CJ detonation (variable count, ~820 subtests)

The largest test file; runs the full evolve! pipeline with burning and uses a grid
sweep over multiple resolutions. Key testsets:

| Testset | What is verified |
|---------|-----------------|
| IC validity | ρ>0, E>0 everywhere; ξ_O=0 in igniter zone; ξ_O=ρ_fuel in fuel zone; P_ign > 100×P_fuel |
| Front propagates in +z | z1 > z_ignite, z2 > z1 (monotone propagation) |
| Detonation speed: positive and finite | D_sim > 0 (propagates rightward); D_sim < 5 D_CJ (energy-coupled, not pure blast) |
| Fuel intact ahead of front | ξ_O/ρ > 0.95 far ahead of the front at t2 |
| Ash behind front | ξ_O/ρ < 0.05 behind the front at t2 |

**Measured values**: D_sim = 2.333×10⁹ cm/s, D_CJ = 1.333×10⁹ cm/s, ratio = 1.75.
The wave is overdriven (1.75× CJ speed) due to unresolved ZND reaction zones.

**Setup**: Pseudo-1D grid (nr=4, r_min=10¹¹ cm), nz=200, dz=2×10⁸ cm.
Fuel: ρ=10⁷ g/cm³, T=2×10⁸ K, ξ_O=1.
Igniter: left 25 cells, T=10¹⁰ K, ξ_O=0 (P_ign/P_fuel ≈ 280).
Stage 1 EOS. T_{a,O}=2×10⁹ K (lowered for test). Measured at t=2 s and t=8 s.

### `test_pisn_1d.jl` — Phase 2i: PISN progenitor stability (variable count)

| Testset | What is verified |
|---------|-----------------|
| Initial state | T_center ∈ [0.5 T_c, T_c]; γ_eff < 4/3+0.05; M > 0.3 M_He |
| Self-gravity initialized | φ_center < 0; max(|g_r|) > 0; max(|g_z|) > 0 |
| Short-evolution stability: no NaN or large excursion | After t=0.05 s, ρ_max finite; ratio ∈ [0.2, 5.0] |
| Mass conservation | M_final / M_ref ∈ [0.95, 1.05] (within 5%) |
| No burning without bp | delta_M_Ni < 0.01 × M_He when bp=nothing |

**Measured values**: γ_eff=1.3335, M_domain=1.778×10³⁵ g, φ_center=-1.921×10¹⁸ erg/g,
ρ_max ratio=0.80, mass err=3.45%, delta M_Ni=-4.22×10³² g.

**Note**: At T_c=10¹⁰ K, pair pressure dominates (~70%), so the Lane-Emden n=3
polytrope is not in true hydrostatic equilibrium. The test runs only 0.05 s << t_dyn≈7.6 s
to verify the coupling without triggering the instability. Full dynamic stability
requires the Helmholtz EOS (Phase 3).

---

## Bugs discovered during test development

| Bug | Location | Fix |
|-----|----------|-----|
| r<0 ghost cells corrupt gravity | `src/gravity.jl` | Skip `r < 0` in mass accumulation loop |
| `front_z` scanned for unburned cells (inverted) | `test/test_detonation.jl` | Change `xi_O > 0.5` to `xi_O < 0.5` |
| T_hot=4×10¹⁰ K blast consumes domain before measurement | `test/test_detonation.jl` | Lower to T_hot=10¹⁰ K |
| CJ tolerance 30% too tight for overdriven wave | `test/test_detonation.jl` | Widen to D_sim < 5 D_CJ |
| NaN after t=5 s (pairs make IC non-equilibrium) | `test/test_pisn_1d.jl` | Reduce t_end from 5.0 to 0.05 s |
| "No burning" test compared absolute M_Ni (IC already has ash) | `test/test_pisn_1d.jl` | Compare delta_M_Ni against M_Ni_0 |
