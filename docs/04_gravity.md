# Self-Gravity

## Method overview (`src/gravity.jl`)

Self-gravity is computed as a multipole expansion in spherical coordinates, binned from
the cylindrical (r,z) grid. The expansion uses Legendre polynomials up to l=8:

```
Φ(R,θ) = -G Σ_{l=0,2,4,6,8} [A_l(R) Y_l^0(θ) + B_l(R) Y_l^0(θ)]
```

where `A_l` and `B_l` are the inner and outer multipole coefficients determined by
solving the 1D radial Poisson equation for each l-mode.

## Algorithm

1. **Mass binning**: Loop over all cells `(i,j)`, compute `R = sqrt(r² + z²)` and
   `cos θ = z/R`. Accumulate mass into spherical shells at resolution `dR`:
   ```
   delta_rho[k] += ρ(i,j) × P_l(cos θ) × dV / vol_shell[k]
   ```
   where `dV = 2π r dr dz` (cylindrical volume element).

   **Critical**: axis ghost cells have `grid.r[i] < 0`, giving `dV < 0` and corrupting
   the accumulation. These cells must be skipped:
   ```julia
   r = grid.r[i]
   if r < zero(T); continue; end
   ```
   Equatorial ghost cells (`grid.z[j] < 0`, j=1,2,3) have `r > 0` and correctly
   represent the lower hemisphere — they are included.

2. **Radial Poisson solve**: For each l-mode, solve the 1D ODE:
   ```
   d²Φ_l/dR² + (2/R) dΦ_l/dR - l(l+1)/R² Φ_l = 4πG delta_rho_l
   ```
   via the Thomas algorithm (tridiagonal solver) with boundary conditions:
   - Inner: Φ_l finite at R→0 (regularity)
   - Outer: Φ_l → 0 as R→∞ (vacuum)

3. **Interpolation**: Map the spherical-shell potential back to the (r,z) grid by
   evaluating `Φ(r,z) = Σ_l Φ_l(R) P_l(cos θ)`.

4. **Gradient**: Finite-difference the potential to get `g_r = -∂Φ/∂r` and
   `g_z = -∂Φ/∂z` on the cylindrical grid.

5. **Source application**: `apply_gravity_source!(dU, U, grav, grid)` adds gravity
   to the momentum and energy equations:
   ```
   dU[2] += ρ g_r     (radial momentum)
   dU[3] += ρ g_z     (axial momentum)
   dU[5] += ρ(v_r g_r + v_z g_z)   (energy)
   ```

## GravityState

```julia
struct GravityState{T,A}
    phi   :: A    # gravitational potential φ(i,j)  [erg/g]
    g_r   :: A    # radial gravity g_r(i,j)         [cm/s²]
    g_z   :: A    # axial gravity g_z(i,j)          [cm/s²]
    ...           # shell mass arrays for Poisson solve
end
```

## Integration into the time step

Gravity is frozen at the beginning-of-step state Uⁿ and applied as an operator-split
source after the RK3 hydro update. This is equivalent to a Godunov-split approach
and is first-order accurate in the gravity-hydro coupling (sufficient for the mass
scales and dynamical times relevant to PISN).

The `evolve!` function calls:
```julia
update_gravity!(grav, U, grid)   # once per step, on Uⁿ
rk3_step!(...)                    # hydro (gravity frozen)
apply_gravity_source!(dU, U, grav, grid)   # applied inside RK3 stages
```

## Accuracy

On a 16×16 test grid with an 80 M☉ PISN progenitor:
- Central potential: φ_center ≈ -1.92×10¹⁸ erg/g (within ~10% of analytic)
- Gravity gradients: |g_r|, |g_z| > 0 throughout the star
- Monopole 1/R accuracy: ~10% on coarse grids (sufficient for coupling test)

True accuracy improves with resolution; production runs will use 256×256 or finer.
