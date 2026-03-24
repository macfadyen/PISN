# Nuclear Burning Network

## Two-species Arrhenius network (`src/nuclear_burning.jl`)

The nuclear burning is a simplified 2-species network:

```
O  →  Si  (oxygen burning,  Q_O  = 5.0×10¹⁷ erg/g)
Si →  Ni  (silicon burning, Q_Si = 1.9×10¹⁷ erg/g)
```

Ni56 is treated as the ash of silicon burning (stable endpoint in the network).

## Reaction rates

Arrhenius form for each species:

```
dξ_O/dt  = -ξ_O  / (τ_O0  × exp(T_{a,O}  / T))
dξ_Si/dt = -ξ_Si / (τ_Si0 × exp(T_{a,Si} / T)) + source_from_O
```

Default parameters (suitable for realistic PISN conditions):

| Parameter | Value | Meaning |
|-----------|-------|---------|
| Q_O | 5.0×10¹⁷ erg/g | Oxygen burning energy release |
| Q_Si | 1.9×10¹⁷ erg/g | Silicon burning energy release |
| T_{a,O} | 2.4×10¹⁰ K | Oxygen activation temperature |
| T_{a,Si} | 4.0×10¹⁰ K | Silicon activation temperature |
| τ_{O,0} | 1×10⁻³ s | Oxygen burning timescale prefactor |
| τ_{Si,0} | 1×10⁻⁴ s | Silicon burning timescale prefactor |
| T_floor | 5×10⁸ K | Minimum temperature for burning |

For the detonation test (Phase 2h), T_{a,O} is lowered to 2×10⁹ K so that
post-shock temperatures (~7×10⁹ K) trigger burning within the test domain size.

## Exact integrator (`burn_cell`)

For a fixed temperature T (frozen during one operator-split step), the O-depletion
equation has an exact exponential solution:

```julia
rate_O  = 1 / (tau_O0  * exp(T_a_O  / T))
ξ_O_new = ξ_O * exp(-rate_O * dt)
delta_O = ξ_O - ξ_O_new
```

Silicon similarly:
```julia
rate_Si  = 1 / (tau_Si0 * exp(T_a_Si / T))
ξ_Si_new = ξ_Si * exp(-rate_Si * dt) + (1 - exp(-rate_Si * dt)) * delta_O
```

The energy deposited into the cell:
```
ΔE = ρ (Q_O × delta_O + Q_Si × delta_Si)
```

This is exact for the stiff ODE at fixed T, eliminating the need for sub-cycling
as long as operator splitting is used.

## Operator splitting

Burning is applied after the full SSP-RK3 hydro update:

```julia
rk3_step!(...)             # pure hydro (no burning)
burn_step!(U, bp, grid)    # update ξ_O, ξ_Si, E in-place
```

This is first-order Lie-Trotter splitting. The burning step updates:
- `U[5]` (total energy E): add ΔE
- `U[6]` (ρξ_O): update O mass
- `U[7]` (ρξ_Si): update Si mass

## Burning diagnostics

`burning_diagnostics(U, grid)` returns:

| Field | Meaning |
|-------|---------|
| `E_nuc` | Total nuclear energy released per second (erg/s) |
| `M_Ni` | Total Ni56 mass (g) = ρ × (1 - ξ_O - ξ_Si) × dV integrated |
| `M_O` | Total remaining oxygen mass (g) |
| `M_Si` | Total silicon mass (g) |

## Detonation physics

The Chapman-Jouguet (CJ) detonation speed for a strong detonation (fuel at rest):

```
D_CJ = sqrt(2(γ²-1) Q_O)   [strong detonation limit]
     ≈ 1.33×10⁹ cm/s        [γ_eff ≈ 5/3 at T_fuel = 2×10⁸ K]
```

With unresolved reaction zones (cell size dz = 2×10⁸ cm >> ZND length ~1 cm),
the burning energy is deposited in the same cell as the shock. This maintains
perpetual overdrive: the measured detonation speed is D_sim ≈ 1.75 D_CJ.
True CJ convergence would require sub-ZND resolution or a detonation propagation
model (e.g., level-set front tracking). For PISN purposes, the key check is that
energy release is coupled to the shock (D_sim < 5 D_CJ) and the wave propagates
in the correct direction.
