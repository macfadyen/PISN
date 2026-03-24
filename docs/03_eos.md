# Stage 1 Equation of State

## Components

The Stage 1 EOS (`src/eos.jl`) sums three contributions:

```
P = P_gas + P_rad + P_pairs
ρe = ρe_gas + ρe_rad + ρe_pairs
```

### Gas pressure (non-degenerate, fully ionized)

```
P_gas = ρ k_B T / (μ m_p)
ρe_gas = P_gas / (γ_ideal - 1)   with γ_ideal = 5/3
```

The mean molecular weight for a fully ionized O/Si/He mixture:
```
μ = 1 / (2 ξ_O/16 + 14/15 ξ_Si/28 + 2 ξ_He/4 + ...)
```
- Pure O (ξ_O=1): μ = 16/9 ≈ 1.778
- Pure Si: μ = 28/15 ≈ 1.867
- Pure He (ash): μ = 4/3 ≈ 1.333

### Radiation pressure

```
P_rad = (a T⁴) / 3     [a = 7.5657×10⁻¹⁵ erg/cm³/K⁴]
ρe_rad = a T⁴ = 3 P_rad
```

### Electron-positron pair pressure (Fowler-Hoyle analytic approximation)

The pair fraction approximation (CLAUDE_PISN.md Eq. 2.3):
```
f_pair = exp(-x) / (1 + exp(-x))    x = T_me / T
T_me = m_e c² / k_B = 5.93×10⁹ K
```

Pair contributions (treating pairs as ultra-relativistic):
```
P_pairs = (11/12) f_pair × a T⁴ / 3
ρe_pairs = 3 P_pairs
```

**Limitation**: This approximation gives γ_eff ≥ 4/3 always. The true softening
below 4/3 (which triggers the pair instability) requires the full Helmholtz EOS
(Timmes & Swesty 2000). The Stage 1 EOS documents the near-critical regime but
cannot simulate the onset of collapse.

## Effective adiabatic index

```
γ_eff = (P / (ρe)) × (1 + d ln P / d ln ρ|_S)
```

Computed via numerical differentiation: `gamma_eff(ρ, T, ξO, ξSi)`.

At representative conditions:
| T (K) | ρ (g/cm³) | f_pair | γ_eff |
|--------|-----------|--------|-------|
| 10⁷ | 10⁶ | ~0 | 5/3 ≈ 1.667 |
| 10⁹ | 10⁶ | ~0 | ~1.60 (rad. increasing) |
| 10¹⁰ | 10⁵ | 0.82 | 1.3335 ≈ 4/3 |

At T = 10¹⁰ K (PISN onset): P_pairs ≈ 70% of total pressure,
γ_eff ≈ 4/3 + ε (marginally stable, not yet unstable).

## Temperature inversion

`temperature_from_energy(ρ, ρe, ξO, ξSi)` recovers T from total internal energy
density using Newton iteration:

```
f(T) = internal_energy_density(ρ, T, ξO, ξSi) - ρe = 0
T_{n+1} = T_n - f(T_n) / f'(T_n)
```

Convergence tolerance: relative error < 10⁻¹⁰. Starting guess from radiation
dominance: `T₀ = (ρe / a)^(1/4)`. Typically converges in 3–5 iterations.

## Sound speed

```
cs² = γ_eff × P / ρ
```

Computed directly (not via finite differences) for efficiency in the CFL step.

## EOS dispatch

The `gpu_kernels.jl` kernels branch on `grid.gamma`:
- `gamma > 0`: ideal gas; uses `ideal_sound_speed` and simple P = (γ-1)(E - ½ρv²)
- `gamma ≤ 0`: Stage 1 pair EOS; calls `cons_to_prim_scalar` which inverts T from E

The branch is evaluated once per kernel launch (grid parameter), not per cell, so
there is no per-cell branch divergence.
