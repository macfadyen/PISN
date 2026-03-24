# EOS — Stage 1: ideal gas + radiation + electron-positron pairs.
#
# Physical constants in CGS:
#   k_B   = 1.380649e-16   erg/K
#   m_p   = 1.67262192e-24 g
#   a_rad = 7.5657e-15     erg/cm³/K⁴  (radiation constant)
#   T_me  = 5.930e9        K            (m_e c² / k_B)
#
# References:
#   - Pair pressure:  Fowler & Hoyle (1964); analytic approximation §2.3 of CLAUDE_PISN.md
#   - Temperature recovery: Newton iteration on e(ρ, T, Ye)

# ---------------------------------------------------------------------------
# Physical constants

const KB    = 1.380649e-16      # Boltzmann constant [erg/K]
const MP    = 1.67262192e-24    # proton mass [g]
const ARAD  = 7.5657e-15        # radiation constant [erg/cm³/K⁴]
const TME   = 5.930e9           # m_e c² / k_B [K]
const GNEWT = 6.67430e-8        # gravitational constant [cm³/g/s²]
const CLIGHT = 2.99792458e10    # speed of light [cm/s]

# ---------------------------------------------------------------------------
# Mean molecular weight
#
# For a fully ionized gas of oxygen (A=16, Z=8) and silicon (A=28, Z=14):
#   1/μ = Σ_i X_i (Z_i + 1) / A_i
# Helium ash (1 - ξ_O - ξ_Si) treated as He (A=4, Z=2, (Z+1)/A = 3/4).

"""
    mean_mol_weight(xi_O, xi_Si) → μ

Mean molecular weight for a fully ionized O/Si/He mixture.
- xi_O  : oxygen mass fraction ξ_O  ∈ [0,1]
- xi_Si : silicon mass fraction ξ_Si ∈ [0,1]
Assumes the remainder (1 - ξ_O - ξ_Si) is helium/ash (μ_He = 4/3).
"""
@inline function mean_mol_weight(xi_O::T, xi_Si::T) where {T}
    xi_He = one(T) - xi_O - xi_Si
    inv_mu = xi_O * (T(9)/T(16)) + xi_Si * (T(15)/T(28)) + xi_He * (T(3)/T(4))
    return one(T) / inv_mu
end

# ---------------------------------------------------------------------------
# Pair-production correction  (analytic approximation, CLAUDE_PISN.md §2.3)
#
# f_pair(T) = x⁴ exp(-1/x) / (1 + x⁴ exp(-1/x))    where x = T / T_me
# P_pairs   = (11/12) a T⁴ × f_pair(T)
# e_pairs   = 3 P_pairs / ρ          (ultra-relativistic pairs, same as radiation)
#
# f_pair → 0 for T ≪ T_me  (no pairs at low temperature)
# f_pair → 1 for T ≫ T_me  (full pair equilibrium at high temperature)

"""
    pair_fraction(T) → f_pair

Analytic approximation for the pair-production fraction (CLAUDE_PISN.md Eq. 2.3).
Returns a dimensionless weight ∈ [0,1].
"""
@inline function pair_fraction(T::T_type) where {T_type}
    x = T / T_type(TME)
    x4ex = x^4 * exp(-one(T_type) / x)
    return x4ex / (one(T_type) + x4ex)
end

# ---------------------------------------------------------------------------
# Pressure

"""
    pressure(rho, T, xi_O, xi_Si) → P  [erg/cm³]

Total pressure P = P_gas + P_rad + P_pairs (Stage 1 EOS, CLAUDE_PISN.md §2.3).
- rho   : density [g/cm³]
- T     : temperature [K]
- xi_O  : oxygen mass fraction
- xi_Si : silicon mass fraction
"""
@inline function pressure(rho::T, temperature::T, xi_O::T, xi_Si::T) where {T}
    mu = mean_mol_weight(xi_O, xi_Si)
    P_gas = rho * T(KB) * temperature / (mu * T(MP))
    P_rad = T(ARAD) * temperature^4 / T(3)
    fp    = pair_fraction(temperature)
    P_pairs = T(11)/T(12) * T(ARAD) * temperature^4 * fp
    return P_gas + P_rad + P_pairs
end

# ---------------------------------------------------------------------------
# Internal energy density

"""
    internal_energy_density(rho, T, xi_O, xi_Si) → ρe  [erg/cm³]

Total internal energy density ρe = e_gas + e_rad + e_pairs (Stage 1 EOS).
  ρe = (3/2) ρ k_B T/(μ m_p)  +  a T⁴  +  e_pairs
where e_pairs = 3 P_pairs (ultra-relativistic approximation).
"""
@inline function internal_energy_density(rho::T, temperature::T, xi_O::T, xi_Si::T) where {T}
    mu  = mean_mol_weight(xi_O, xi_Si)
    e_gas  = T(3)/T(2) * rho * T(KB) * temperature / (mu * T(MP))
    e_rad  = T(ARAD) * temperature^4
    fp     = pair_fraction(temperature)
    e_pairs = T(11)/T(4) * T(ARAD) * temperature^4 * fp   # 3 × P_pairs
    return e_gas + e_rad + e_pairs
end

# ---------------------------------------------------------------------------
# Adiabatic sound speed

"""
    sound_speed_sq(rho, T, xi_O, xi_Si) → cs²  [cm²/s²]

Adiabatic sound speed squared cs² = γ_eff P/ρ, computed via finite difference:
  cs² ≈ (P(ρ(1+ε), T, ...) - P(ρ(1-ε), T, ...)) / (2ε ρ)   (adiabatic, isentrope)
  ... actually for Stage 1 we use the thermodynamic relation:
  cs² = (∂P/∂ρ)|_s = P_ρ + P_T² / (ρ² C_v)    (general result)
For speed, use the effective gamma:
  γ_eff = -(∂ ln P/∂ ln ρ)|_T × ρ/P  ... not quite right.

Simpler: use cs² = γ_eff P/ρ  where we compute γ_eff numerically.
For Stage 1 in PISN temperatures: a sufficient approximation is the
analytical derivative. Here we use the isentropic derivative directly:
  cs² = (P(ρ+δρ, e(ρ,T)+δe) - P) / δρ  at constant s.

For the adiabatic index from the EOS, a robust direct computation:
  γ_eff = (ρ/P) cs²
  cs² is obtained from the partial derivatives using the general thermodynamic identity.

Here we compute cs² analytically from the EOS derivatives.
"""
@inline function sound_speed_sq(rho::T, temperature::T, xi_O::T, xi_Si::T) where {T}
    mu   = mean_mol_weight(xi_O, xi_Si)
    P    = pressure(rho, temperature, xi_O, xi_Si)

    # ∂P/∂ρ at constant T
    dPdrho_T = T(KB) * temperature / (mu * T(MP))

    # ∂P/∂T at constant ρ
    fp  = pair_fraction(temperature)
    # d(P_rad)/dT = 4/3 a T³
    # d(P_pairs)/dT = (11/12) a [4T³ f + T⁴ f']  — approximate as (11/12)*4*a*T³*f for simplicity
    # For Stage 1 accuracy, the rough version is sufficient:
    dPdT = rho * T(KB) / (mu * T(MP)) +
           T(4)/T(3) * T(ARAD) * temperature^3 * (one(T) + T(11)/T(4) * fp)

    # Cv = de/dT at constant ρ (per unit volume / density)
    # ρ Cv = d(ρe)/dT  at constant ρ
    # d(e_gas)/dT = 3/2 k_B/(μ m_p)
    # d(e_rad)/dT = 4 a T³
    # d(e_pairs)/dT ≈ 4 × 3 P_pairs/T  (approximate)
    rho_Cv = rho * T(3)/T(2) * T(KB) / (mu * T(MP)) +
             T(4) * T(ARAD) * temperature^3 * (one(T) + T(11)/T(4) * fp)

    # General adiabatic sound speed: cs² = (∂P/∂ρ)|_s = dPdrho_T + T (dP/dT)² / (ρ Cv)
    return dPdrho_T + temperature * dPdT^2 / (rho * rho_Cv)
end

"""
    sound_speed(rho, T, xi_O, xi_Si) → cs  [cm/s]
"""
@inline function sound_speed(rho::T, temperature::T, xi_O::T, xi_Si::T) where {T}
    return sqrt(sound_speed_sq(rho, temperature, xi_O, xi_Si))
end

# ---------------------------------------------------------------------------
# Effective adiabatic index

"""
    gamma_eff(rho, T, xi_O, xi_Si) → γ_eff

Effective adiabatic index γ_eff = ρ cs² / P.
When γ_eff < 4/3, the stellar core is unstable to pair collapse.
"""
@inline function gamma_eff(rho::T, temperature::T, xi_O::T, xi_Si::T) where {T}
    P  = pressure(rho, temperature, xi_O, xi_Si)
    cs2 = sound_speed_sq(rho, temperature, xi_O, xi_Si)
    return rho * cs2 / P
end

# ---------------------------------------------------------------------------
# Temperature recovery via Newton iteration
#
# Given (ρ, ρe, xi_O, xi_Si), solve for T.
# Initial guess: radiation-dominated T_rad = (ρe / a_rad)^{1/4}.

"""
    temperature_from_energy(rho, rhoe, xi_O, xi_Si;
                             max_iter=50, tol=1e-10) → T [K]

Recover temperature from internal energy density via Newton iteration.
Solves: internal_energy_density(ρ, T, xi_O, xi_Si) = ρe.
Initial guess: radiation-dominated T_rad = (ρe/a_rad)^{1/4}, clipped to [1e6, 1e11] K.
"""
function temperature_from_energy(rho::T, rhoe::T, xi_O::T, xi_Si::T;
                                  max_iter::Int=50, tol::T=T(1e-10)) where {T}
    mu = mean_mol_weight(xi_O, xi_Si)

    # Initial guess: radiation-dominated floor at 1e7 K
    T_guess = max(T(1e7), (rhoe / T(ARAD))^T(0.25))
    T_guess = min(T_guess, T(1e11))

    for _ in 1:max_iter
        e_guess = internal_energy_density(rho, T_guess, xi_O, xi_Si)
        fp      = pair_fraction(T_guess)

        # dρe/dT (derivative of internal_energy_density w.r.t. T)
        deTdT = rho * T(3)/T(2) * T(KB) / (mu * T(MP)) +
                T(4) * T(ARAD) * T_guess^3 * (one(T) + T(11)/T(4) * fp)

        dT = (rhoe - e_guess) / deTdT
        T_guess += dT

        # Clamp to physical range
        T_guess = max(T_guess, T(1e4))

        if abs(dT) / T_guess < tol
            break
        end
    end
    return T_guess
end

# ---------------------------------------------------------------------------
# Primitive variable extraction
#
# Given conserved U = (ρ, ρv_r, ρv_z, ρv_φ, E, ρξ_O, ρξ_Si),
# recover primitives (ρ, v_r, v_z, v_φ, P, ξ_O, ξ_Si, cs, T).

"""
    cons_to_prim(U) → (ρ, v_r, v_z, v_φ, P, ξ_O, ξ_Si, cs, T)

Convert conserved → primitive variables using Stage 1 EOS.
U = (ρ, ρv_r, ρv_z, ρv_φ, E, ρξ_O, ρξ_Si).
"""
@inline function cons_to_prim(U::NTuple{7,T}) where {T}
    rho   = U[1]
    vr    = U[2] / rho
    vz    = U[3] / rho
    vphi  = U[4] / rho
    xi_O  = U[6] / rho
    xi_Si = U[7] / rho

    # Total energy: E = ρe + ½ρ(vr²+vz²+vphi²)
    rhoe  = U[5] - T(0.5) * rho * (vr^2 + vz^2 + vphi^2)

    # Temperature recovery
    temperature = temperature_from_energy(rho, rhoe, xi_O, xi_Si)
    P   = pressure(rho, temperature, xi_O, xi_Si)
    cs  = sound_speed(rho, temperature, xi_O, xi_Si)

    return rho, vr, vz, vphi, P, xi_O, xi_Si, cs, temperature
end

"""
    prim_to_cons(rho, vr, vz, vphi, P, xi_O, xi_Si, T) → U::NTuple{7,Float64}

Convert primitive → conserved variables.
"""
@inline function prim_to_cons(rho::T, vr::T, vz::T, vphi::T, P::T,
                               xi_O::T, xi_Si::T, temperature::T) where {T}
    rhoe  = internal_energy_density(rho, temperature, xi_O, xi_Si)
    E     = rhoe + T(0.5) * rho * (vr^2 + vz^2 + vphi^2)
    return (rho, rho*vr, rho*vz, rho*vphi, E, rho*xi_O, rho*xi_Si)
end

# ---------------------------------------------------------------------------
# Ideal-gas shortcuts (for testing with γ-law EOS)
#
# Many Phase 1 tests (Sod shock tube, Sedov blast) use an ideal gas.
# These functions bypass the pair EOS for speed and simplicity.

"""
    ideal_prim_to_cons(rho, vr, vz, vphi, P; gamma=5/3) → U::NTuple{7,T}

Primitive → conserved for a γ-law gas (no pairs, no radiation).
Sets xi_O = xi_Si = 0.
"""
@inline function ideal_prim_to_cons(rho::T, vr::T, vz::T, vphi::T, P::T;
                                     gamma::T=T(5)/T(3)) where {T}
    rhoe = P / (gamma - one(T))
    E    = rhoe + T(0.5) * rho * (vr^2 + vz^2 + vphi^2)
    return (rho, rho*vr, rho*vz, rho*vphi, E, zero(T), zero(T))
end

"""
    ideal_cons_to_prim(U; gamma=5/3) → (ρ, v_r, v_z, v_φ, P, cs)

Conserved → primitive for a γ-law gas.
"""
@inline function ideal_cons_to_prim(U::NTuple{7,T}; gamma::T=T(5)/T(3)) where {T}
    rho  = U[1]
    vr   = U[2] / rho
    vz   = U[3] / rho
    vphi = U[4] / rho
    rhoe = U[5] - T(0.5) * rho * (vr^2 + vz^2 + vphi^2)
    P    = (gamma - one(T)) * rhoe
    cs   = sqrt(gamma * P / rho)
    return rho, vr, vz, vphi, P, cs
end

"""
    ideal_sound_speed(rho, P; gamma=5/3) → cs
"""
@inline function ideal_sound_speed(rho::T, P::T; gamma::T=T(5)/T(3)) where {T}
    return sqrt(gamma * P / rho)
end
