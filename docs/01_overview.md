# Overview and Architecture

## Science goal

Pair-instability supernovae (PISNe) occur when a massive helium core (≳65 M☉) reaches
a central temperature at which electron-positron pair production softens the equation of
state below γ_eff = 4/3. The resulting dynamical instability drives collapse,
explosive oxygen and silicon burning, and either complete disruption (PISN) or pulsational
mass ejection (PPISN).

**PISN.jl** extends this to rapidly rotating progenitors in 2D axisymmetric geometry.
The primary question is whether rotation produces equatorial fallback and a black hole
in the pair-instability mass gap (~50–130 M☉), relevant to the LIGO/Virgo detection
of GW190521. No multi-D rotating PISN simulation exists in the literature.

## Array convention

The conserved-state array has layout `U[q, i, j]` where:
- `q = 1`: density ρ (g/cm³)
- `q = 2`: radial momentum ρv_r
- `q = 3`: axial momentum ρv_z
- `q = 4`: toroidal momentum ρv_φ
- `q = 5`: total energy density E = ρe + ½ρv²
- `q = 6`: oxygen mass density ρξ_O
- `q = 7`: silicon mass density ρξ_Si

Index `i` runs over r (with ghost cells 1..NG on the left, NG+1..NG+nr interior,
NG+nr+1..NG+nr+NG on the right) and similarly `j` for z. `NG = 3` for WENO5.

## Grid

`CylGrid(nr, nz, dr, dz; r_min, z_min, gamma)` defines a uniform cylindrical grid.
The `gamma` field controls the EOS branch:
- `gamma > 0`: ideal gas (used in Phase 1 tests)
- `gamma ≤ 0` (convention `gamma = -1`): Stage 1 pair EOS (Phase 2+)

Ghost cells:
- r-left (axis, i=1..NG): r[i] < 0 — reflecting BC, v_r and v_φ flip sign
- r-right (i=NG+nr+1..end): outflow BC
- z-bottom (j=1..NG): z[j] < 0 — either equatorial-reflect or outflow depending on setup
- z-top (j=NG+nz+1..end): outflow BC

**Important**: axis ghost cells have `r[i] < 0`. Any loop over the full grid that
computes volumes `dV = 2πr dr dz` must skip these cells.

## Module structure

```
PISN.jl         — module declaration + exports
eos.jl          — Stage 1 EOS: P, ρe, cs, γ_eff, T inversion
weno5z.jl       — WENO5-Z scalar weights and reconstructions
characteristic.jl — Roe-average characteristic projection / back-projection
riemann.jl      — HLLC flux vectors for r and z directions
geometry.jl     — CylGrid, interior_range, geom_source, cfl_dt, floors
primitives.jl   — cons_to_prim_scalar, update_primitives!, allocate_primitives
nuclear_burning.jl — BurningParams, burn_cell, burn_step!, burning_diagnostics
gpu_kernels.jl  — KernelAbstractions kernels (flux, RHS, floors, ghost fill)
rk3.jl          — SSP-RK3 stepper, fill_ghosts!, evolve!
initial_conditions.jl — all IC generators (Sod, Sedov, RT, Sedov, PISN, detonation)
io.jl           — HDF5 I/O, diagnostics, explosion_diagnostics
gravity.jl      — GravityState, update_gravity!, apply_gravity_source!
```

## Backend portability

All compute-intensive operations are implemented as KernelAbstractions kernels with a
`(16,16)` workgroup (256 threads, tuned for A100). The same kernel source compiles to
CPU threads, CUDA, or Metal. The Metal extension is registered as a weak dependency:

```julia
[weakdeps]
Metal = "dde4c033-4e86-420c-a63e-0dd931031962"

[extensions]
PISNMetalExt = "Metal"
```

## Development phases

| Phase | Description | Status |
|-------|-------------|--------|
| 1a | CylGrid, NG, interior_range | ✓ |
| 1b | WENO5-Z scalar reconstruction | ✓ |
| 1c | Characteristic WENO5-Z | ✓ |
| 1d | HLLC Riemann solver | ✓ |
| 1e | KA ghost-fill kernels | ✓ |
| 1f | KA flux + RHS kernels | ✓ |
| 1g | SSP-RK3 + evolve! | ✓ |
| 1h | Sod shock tube test | ✓ |
| 1i | Sedov blast test | ✓ |
| 1j | Smooth advection convergence | ✓ |
| 1k | Rayleigh-Taylor instability test | ✓ |
| 2a | Stage 1 EOS | ✓ |
| 2b | Primitive variable cache W | ✓ |
| 2c | Arrhenius nuclear burning | ✓ |
| 2d | Multipole self-gravity | ✓ |
| 2e | FMR 3-level refinement | planned |
| 2f | Hydrostatic equilibrium test | ✓ |
| 2g | PISN analytic IC + explosion diagnostics | ✓ |
| 2h | 1D detonation CJ speed test | ✓ |
| 2i | PISN progenitor stability test | ✓ |
| 3  | Full PISN run (Helmholtz EOS, 256×256) | planned |
