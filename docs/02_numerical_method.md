# Numerical Method

## Governing equations

The 2D Euler equations in cylindrical coordinates (r, z) with azimuthal symmetry
(∂/∂φ = 0) and toroidal velocity v_φ:

```
∂U/∂t + (1/r)∂(r F_r)/∂r + ∂F_z/∂z = S_geom + S_grav + S_burn
```

where `U = (ρ, ρv_r, ρv_z, ρv_φ, E, ρξ_O, ρξ_Si)` and the geometric source term is:

```
S_geom = (0, (P + ρv_φ²)/r, 0, -ρv_rv_φ/r, 0, 0, 0)
```

Gravity and burning enter as operator-split source terms (see §4 and §5 below).

## WENO5-Z reconstruction (Borges et al. 2008)

Fifth-order WENO reconstruction is applied in characteristic variables to minimize
spurious oscillations at contact discontinuities.

**Scalar reconstruction** (`weno5z.jl`):
Given five cell averages `f_{i-2}, ..., f_{i+2}`, the left- and right-biased
interface values are:

```
f^L_{i+1/2} = ω₀ p₀ + ω₁ p₁ + ω₂ p₂
```

where `p₀, p₁, p₂` are the three 3rd-order candidate stencils and the weights are:

```
ω̃ₖ = dₖ / (ε + βₖ)²,   ωₖ = ω̃ₖ / Σω̃
```

The WENO-Z improvement replaces the denominator with `(ε + βₖ + τ₅)²` where
`τ₅ = |β₀ - β₂|` is the global smoothness indicator, giving 5th-order accuracy in
smooth regions and sharper discontinuity capture than standard WENO5-JS.

Parameter `ε = 1e-40` (avoids zero denominator without adding artificial diffusion).

**Characteristic reconstruction** (`characteristic.jl`):
For the 4×4 acoustic system (ρ, v_n, v_t, P), each characteristic field is reconstructed
independently:

1. Compute Roe-averaged sound speed `cs_roe = sqrt(cs_L² cs_R²(ρ_L + ρ_R)) / (sqrt(ρ_L) cs_L + sqrt(ρ_R) cs_R)` (approximately)
2. Project primitive differences to characteristic variables via `project_to_char`
3. Apply `weno5z_left` / `weno5z_right` to each characteristic component
4. Back-project to primitive variables via `project_from_char`

Passive scalars (v_φ, ξ_O, ξ_Si) are advected in the contact characteristic field.

## HLLC Riemann solver (Toro 2009, §10.4)

The HLLC solver provides the interface flux using three wave speeds S_L, S_*, S_R:

```
F_HLLC = F_L + S_L (U*_L - U_L)   if S_L ≤ 0 ≤ S*
         F_R + S_R (U*_R - U_R)   if S* ≤ 0 ≤ S_R
```

Wave speed estimates:
```
S_L = min(v_L - cs_L, v_R - cs_R)
S_R = max(v_L + cs_L, v_R + cs_R)
S_* = (P_R - P_L + ρ_L v_L (S_L - v_L) - ρ_R v_R (S_R - v_R)) /
      (ρ_L (S_L - v_L) - ρ_R (S_R - v_R))
```

For the Stage 1 EOS, the interface energy is reconstructed using the full EOS:
`E_face = internal_energy_density(ρ_face, T_face, ξO_face, ξSi_face) + ½ρ_face v²_face`

Separate implementations for r- and z-direction fluxes: `hllc_flux_r`, `hllc_flux_z`.

## SSP-RK3 time integration (Shu-Osher, `rk3.jl`)

Three-stage strong-stability-preserving Runge-Kutta:

```
U¹ = Uⁿ + Δt L(Uⁿ)
U² = ¾Uⁿ + ¼(U¹ + Δt L(U¹))
Uⁿ⁺¹ = ⅓Uⁿ + ⅔(U² + Δt L(U²))
```

At each sub-stage: fill ghost cells → update primitives W → compute RHS → apply floors.
Gravity is frozen at Uⁿ across all three sub-stages (Strang-split approach).
Burning is operator-split after the full RK3 step.

**CFL condition**:
```
Δt = CFL × min_{i,j}(Δr / (|v_r| + cs), Δz / (|v_z| + cs))
```
Default `CFL = 0.4`.

## Ghost cells and boundary conditions

`fill_ghosts!` dispatches to four face kernels based on `BoundarySpec`:

| Boundary | Kind | Treatment |
|----------|------|-----------|
| r=0 (axis) | `BC_AXIS` | Reflecting: v_r → -v_r, v_φ → -v_φ; ρ, v_z, P, ξ mirrored |
| r=r_max | `BC_OUTFLOW` | Zero-gradient copy of interior cell |
| z=0 | `BC_REFLECT_Z` or `BC_OUTFLOW` | Either equatorial reflect (v_z → -v_z) or outflow |
| z=z_max | `BC_OUTFLOW` | Zero-gradient copy |

The axis BC is applied with care to maintain discrete conservation near r=0: the
reflecting ghost cells give `r_ghost < 0`, and the cylindrical flux integral
`∫(1/r)∂(rF)/∂r dV = (r_{i+1/2} F_{i+1/2} - r_{i-1/2} F_{i-1/2}) Δz` is
naturally zero at the axis because `r_{1/2} = 0`.

## GPU kernels (`gpu_kernels.jl`)

All heavy compute runs as KernelAbstractions kernels with workgroup size `(16,16)`:

| Kernel | Purpose |
|--------|---------|
| `_ghost_r_axis_ka!` | Axis ghost fill |
| `_ghost_r_outflow_ka!` | Radial outflow ghost fill |
| `_ghost_z_top_outflow_ka!` | Top outflow ghost fill |
| `_ghost_z_bot_outflow_ka!` | Bottom outflow / equatorial reflect ghost fill |
| `_flux_r_ka!` | Characteristic WENO5-Z + HLLC in r |
| `_flux_z_ka!` | Characteristic WENO5-Z + HLLC in z |
| `_rhs_ka!` | Flux divergence + cylindrical geometric sources |
| `_apply_floors_ka!` | Density/pressure positivity limiter |

The `_apply_floors_ka!` kernel applies a pressure floor only for ideal gas (gamma > 0).
For Stage 1 EOS (gamma ≤ 0), only the density floor is enforced; the energy `U[5]` is
left unchanged (the iterative temperature inversion handles near-zero internal energies).
