# Primitive variable array and cons→prim conversion.
#
# The primitive array W has NQW=9 components per cell:
#   W[1] = ρ
#   W[2] = v_r
#   W[3] = v_z
#   W[4] = v_φ
#   W[5] = P
#   W[6] = ξ_O
#   W[7] = ξ_Si
#   W[8] = cs    (adiabatic sound speed)
#   W[9] = T     (temperature [K])
#
# Updating W before every RHS evaluation decouples the WENO5-Z reconstruction
# from the EOS and avoids recomputing P on-the-fly inside tight flux kernels.
#
# For ideal-gas tests (gamma_eos > 0): use the γ-law formula P=(γ-1)ρe, cs=√(γP/ρ).
# For Stage 1 physics (gamma_eos ≤ 0): call the pair-production EOS.
#
# The gamma_eos flag is stored in CylGrid.gamma:
#   gamma > 0  →  ideal gas with that γ (fast, for tests)
#   gamma ≤ 0  →  Stage 1 EOS (pair production); gamma stores no meaning

const NQW = 9   # primitive variable count

# ---------------------------------------------------------------------------
# GPU-portable scalar cons→prim conversion at a single cell.
#
# Returns W = (ρ, v_r, v_z, v_φ, P, ξ_O, ξ_Si, cs, T).
# For ideal gas: T is set to P/(ρ k_B / (μ m_p)) using pure-oxygen μ as proxy.
# For Stage 1 EOS: Newton iteration in temperature_from_energy.

"""
    cons_to_prim_scalar(U1..U7, gamma) → (ρ, v_r, v_z, v_φ, P, ξ_O, ξ_Si, cs, T)

Convert a single cell's conserved state to primitives.
`gamma > 0` selects ideal-gas EOS; `gamma ≤ 0` selects Stage 1 pair EOS.
All arguments must be the same floating-point type.
"""
@inline function cons_to_prim_scalar(U1::T, U2::T, U3::T, U4::T, U5::T,
                                      U6::T, U7::T, gamma::T) where {T}
    rho   = U1
    vr    = U2 / rho
    vz    = U3 / rho
    vphi  = U4 / rho
    xi_O  = max(U6 / rho, zero(T))
    xi_Si = max(U7 / rho, zero(T))
    rhoe  = U5 - T(0.5) * rho * (vr^2 + vz^2 + vphi^2)
    rhoe  = max(rhoe, T(1e-30))

    if gamma > zero(T)
        # Ideal gas
        P  = (gamma - one(T)) * rhoe
        P  = max(P, T(1e-30))
        cs = sqrt(gamma * P / rho)
        # Proxy temperature (only used if burning is active)
        mu = mean_mol_weight(xi_O, xi_Si)
        temperature = P * mu * T(MP) / (rho * T(KB))
    else
        # Stage 1 EOS: gas + radiation + pairs
        temperature = temperature_from_energy(rho, rhoe, xi_O, xi_Si)
        P   = pressure(rho, temperature, xi_O, xi_Si)
        P   = max(P, T(1e-30))
        cs  = sound_speed(rho, temperature, xi_O, xi_Si)
    end

    return rho, vr, vz, vphi, P, xi_O, xi_Si, cs, temperature
end

# ---------------------------------------------------------------------------
# GPU kernel: compute W from U for the entire grid.
#
# Thread (i, j): covers full array including ghost cells.

@kernel function _cons_to_prim_ka!(W, @Const(U), @Const(gamma))
    i, j = @index(Global, NTuple)
    @inbounds begin
        ρ, vr, vz, vphi, P, xi_O, xi_Si, cs, T =
            cons_to_prim_scalar(U[1,i,j], U[2,i,j], U[3,i,j], U[4,i,j],
                                U[5,i,j], U[6,i,j], U[7,i,j], gamma)
        W[1,i,j] = ρ
        W[2,i,j] = vr
        W[3,i,j] = vz
        W[4,i,j] = vphi
        W[5,i,j] = P
        W[6,i,j] = xi_O
        W[7,i,j] = xi_Si
        W[8,i,j] = cs
        W[9,i,j] = T
    end
end

"""
    update_primitives!(W, U, grid)

Fill the primitive array W from the conserved array U using the appropriate EOS.
"""
function update_primitives!(W::AbstractArray{T,3},
                             U::AbstractArray{T,3},
                             grid::CylGrid{T}) where {T}
    backend = KA.get_backend(U)
    nr_g = grid.nr + 2*NG
    nz_g = grid.nz + 2*NG
    _cons_to_prim_ka!(backend, _WG2)(W, U, grid.gamma; ndrange=(nr_g, nz_g))
    KA.synchronize(backend)
    return nothing
end

"""
    allocate_primitives(U) → W

Allocate a primitive array W of shape (NQW, size(U,2), size(U,3))
on the same backend as U.
"""
function allocate_primitives(U::AbstractArray{T,3}) where {T}
    W = similar(U, T, NQW, size(U, 2), size(U, 3))
    fill!(W, zero(T))
    return W
end
