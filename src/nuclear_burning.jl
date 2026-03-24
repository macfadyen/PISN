# Simplified two-species nuclear burning with operator-split exponential integrator.
#
# Physics (CLAUDE_PISN.md §2.4):
#   Oxygen burning:   ξ_O  → Si-group   (q_O ≈ 5.0×10¹⁷ erg/g, T_a,O ≈ 2.4×10¹⁰ K)
#   Silicon burning:  ξ_Si → Fe/Ni-group (q_Si ≈ 1.9×10¹⁷ erg/g, T_a,Si ≈ 4.0×10¹⁰ K)
#
# Reaction rates (Arrhenius):
#   τ_O  = τ_{O,0}  × exp(T_{a,O}  / T)
#   τ_Si = τ_{Si,0} × exp(T_{a,Si} / T)
#
# Exact (exponential) integrator for fixed T over interval Δt:
#   Δξ_O  = ξ_O  × (exp(-Δt/τ_O) - 1)                        [O → Si]
#   Δξ_Si = ξ_Si × (exp(-Δt/τ_Si) - 1) + (-Δξ_O) × prod_O   [Si consumption + O→Si production]
#   ΔE    = ρ (q_O |Δξ_O| + q_Si |Δξ_Si|)
#
# prod_O is the fraction of oxygen ash that becomes silicon (here prod_O = 1.0,
# i.e., all O ash enters the silicon pool).
#
# Ni56 tracking: X_Ni = 1 - ξ_O - ξ_Si (stored implicitly; no separate variable needed).
#
# Operator splitting: applied after each RK sub-stage (Strang splitting possible
# but Godunov splitting sufficient for the timescale separation here).
#
# Reference: CLAUDE_PISN.md §2.4.

# ---------------------------------------------------------------------------
# Burning parameters

"""
    BurningParams{T}

Parameters for the two-species nuclear burning model.
"""
struct BurningParams{T<:AbstractFloat}
    q_O      :: T   # oxygen burning energy release [erg/g]  ≈ 5.0e17
    q_Si     :: T   # silicon burning energy release [erg/g] ≈ 1.9e17
    T_a_O    :: T   # oxygen activation temperature [K]      ≈ 2.4e10
    T_a_Si   :: T   # silicon activation temperature [K]     ≈ 4.0e10
    tau_O0   :: T   # oxygen rate constant [s]  (to be calibrated)
    tau_Si0  :: T   # silicon rate constant [s] (to be calibrated)
    T_floor  :: T   # minimum temperature to evaluate burning [K] (avoids exp overflow)
end

"""
    BurningParams(; T=Float64, tau_O0=1e-3, tau_Si0=1e-4, T_floor=1e9)

Construct burning parameters with fiducial values.
`tau_O0` and `tau_Si0` in seconds; calibrate against 1D PISN models (Phase 2i).
"""
function BurningParams(;T::Type{F}=Float64,
                        tau_O0::Real=1e-3,
                        tau_Si0::Real=1e-4,
                        T_floor::Real=1e9) where {F<:AbstractFloat}
    return BurningParams{F}(
        F(5.0e17),   # q_O
        F(1.9e17),   # q_Si
        F(2.4e10),   # T_a_O
        F(4.0e10),   # T_a_Si
        F(tau_O0),
        F(tau_Si0),
        F(T_floor)
    )
end

# ---------------------------------------------------------------------------
# Per-cell burning step (GPU-callable inline function)

"""
    burn_cell(rho, xi_O, xi_Si, E, temperature, dt, bp) → (xi_O_new, xi_Si_new, E_new)

Apply the exponential burning integrator over time Δt to a single cell.
Uses the temperature at the start of the interval (operator split, temperature
held fixed during the burning step).
If T < T_floor, returns unchanged values (no burning at low temperature).
"""
@inline function burn_cell(rho::T, xi_O::T, xi_Si::T, E::T,
                            temperature::T, dt::T,
                            bp::BurningParams{T}) where {T}
    if temperature < bp.T_floor
        return xi_O, xi_Si, E
    end

    # Reaction timescales
    tau_O  = bp.tau_O0  * exp(bp.T_a_O  / temperature)
    tau_Si = bp.tau_Si0 * exp(bp.T_a_Si / temperature)

    # Exponential depletion
    fO  = exp(-dt / tau_O)
    fSi = exp(-dt / tau_Si)

    Δxi_O  = xi_O  * (fO  - one(T))     # ≤ 0
    Δxi_Si = xi_Si * (fSi - one(T)) - Δxi_O   # Si source from O burning

    # Clamp to [0,1] (oxygen can't go negative)
    xi_O_new  = max(xi_O  + Δxi_O,  zero(T))
    xi_Si_new = max(xi_Si + Δxi_Si, zero(T))

    # Correct Δ values after clamping
    Δxi_O_actual  = xi_O_new  - xi_O
    Δxi_Si_actual = xi_Si_new - xi_Si

    # Energy release
    ΔE = rho * (bp.q_O * (-Δxi_O_actual) + bp.q_Si * (-Δxi_Si_actual))
    E_new = E + ΔE

    return xi_O_new, xi_Si_new, E_new
end

# ---------------------------------------------------------------------------
# GPU kernel: apply burning to all interior cells.
#
# Requires W[9,:,:] = temperature (computed by update_primitives! beforehand).
# Updates U[6:7,:,:] (ρξ_O, ρξ_Si) and U[5,:,:] (E) in place.

@kernel function _burn_step_ka!(U, @Const(W), @Const(dt), @Const(ng), bp::BurningParams)
    ti, tj = @index(Global, NTuple)
    i = ng + ti
    j = ng + tj

    @inbounds begin
        rho         = U[1, i, j]
        xi_O        = U[6, i, j] / rho
        xi_Si       = U[7, i, j] / rho
        E           = U[5, i, j]
        temperature = W[9, i, j]

        xi_O_new, xi_Si_new, E_new = burn_cell(rho, xi_O, xi_Si, E, temperature, dt, bp)

        U[6, i, j] = rho * xi_O_new
        U[7, i, j] = rho * xi_Si_new
        U[5, i, j] = E_new
    end
end

"""
    burn_step!(U, W, grid, dt, bp)

Apply one nuclear burning step of duration `dt` to all interior cells.
`W` must be up to date (call `update_primitives!` first to populate W[9] = T).
"""
function burn_step!(U::AbstractArray{T,3},
                    W::AbstractArray{T,3},
                    grid::CylGrid{T},
                    dt::T,
                    bp::BurningParams{T}) where {T}
    backend = KA.get_backend(U)
    nr, nz = grid.nr, grid.nz
    ng = NG
    _burn_step_ka!(backend, _WG2)(U, W, dt, ng, bp; ndrange=(nr, nz))
    KA.synchronize(backend)
    return nothing
end

# ---------------------------------------------------------------------------
# Diagnostic: total nuclear energy released and Ni56 mass

"""
    burning_diagnostics(U, grid) → (E_nuc, M_Ni56, M_O_remaining, M_Si_remaining)

Compute total nuclear energy released (via composition change from t=0 reference),
total Ni56 mass, and remaining fuel masses.
Ni56 mass fraction: X_Ni = 1 - ξ_O - ξ_Si (ash = silicon burning product).
"""
function burning_diagnostics(U::AbstractArray{T,3},
                              grid::CylGrid{T}) where {T}
    ir, iz = interior_range(grid)
    U_cpu  = Array(U[:, ir, iz])
    M_Ni   = zero(T)
    M_O    = zero(T)
    M_Si   = zero(T)

    for (jj, j) in enumerate(iz), (ii, i) in enumerate(ir)
        r   = grid.r[i]
        dV  = 2*T(π) * r * grid.dr * grid.dz
        rho = U_cpu[1, ii, jj]
        xi_O  = U_cpu[6, ii, jj] / rho
        xi_Si = U_cpu[7, ii, jj] / rho
        X_Ni  = one(T) - xi_O - xi_Si
        M_Ni += rho * X_Ni * dV
        M_O  += rho * xi_O  * dV
        M_Si += rho * xi_Si * dV
    end
    return (; M_Ni, M_O, M_Si)
end
