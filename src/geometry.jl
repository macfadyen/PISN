# Grid and cylindrical geometry for 2D (r, z) PISN simulations.
#
# Grid layout:
#   - Physical domain: r ∈ [0, r_max], z ∈ [z_min, z_max]
#   - Ghost cell layers: NG = 3 on all sides
#   - Array storage: U[q, i, j]  (q = 1..NQ, i = r-index, j = z-index)
#   - Interior cells: i = NG+1..NG+nr,  j = NG+1..NG+nz
#   - Cell centers:   r_i = (i - NG - 0.5) * dr   (i = NG+1 gives r = 0.5*dr ≈ 0)
#   - Cell interfaces: r_{i+1/2} = (i - NG) * dr
#
# Cylindrical FV update (CLAUDE_PISN.md §2.1):
#   ∂U/∂t = - [r_{i+1/2} F_r^{i+1/2} - r_{i-1/2} F_r^{i-1/2}] / (r_i Δr)
#           - [F_z^{j+1/2} - F_z^{j-1/2}] / Δz
#           + S(U, r_i)
#
# Geometric source terms (no gravity in Phase 1):
#   S[2] = (P + ρv_φ²) / r_i        r-momentum: pressure + centrifugal
#   S[4] = -ρ v_r v_φ / r_i         φ-momentum: angular momentum transport
#   All others = 0

const NG = 3   # number of ghost cell layers (WENO5 needs 3)
const NQ = 7   # number of conserved variables

"""
    CylGrid{T}

Grid descriptor for the 2D cylindrical (r, z) domain.

Fields:
- nr, nz   : number of interior cells in r and z
- dr, dz   : cell sizes [cm]
- r_min    : minimum physical r (should be 0 for axis problems)
- z_min    : minimum physical z (negative for full-plane, 0 for half-plane)
- r        : cell-center r coordinates (length nr+2*NG)
- z        : cell-center z coordinates (length nz+2*NG)
- r_face   : r-face positions r_{i+1/2} (length nr+2*NG+1)
- ng       : number of ghost layers (= NG = 3)
- gamma    : adiabatic index (used for ideal-gas tests)
"""
struct CylGrid{T<:AbstractFloat}
    nr     :: Int
    nz     :: Int
    dr     :: T
    dz     :: T
    r_min  :: T
    z_min  :: T
    r      :: Vector{T}   # cell-center r, length nr + 2NG
    z      :: Vector{T}   # cell-center z, length nz + 2NG
    r_face :: Vector{T}   # r-face positions r_{i+1/2}, length nr + 2NG + 1
    ng     :: Int
    gamma  :: T
end

"""
    CylGrid(nr, nz, dr, dz; r_min=0.0, z_min=-(nz*dz)/2, gamma=5/3)

Construct a 2D cylindrical grid with nr × nz interior cells.
"""
function CylGrid(nr::Int, nz::Int, dr::T, dz::T;
                 r_min::T=zero(T),
                 z_min::T=-(nz*dz)/2,
                 gamma::T=T(5)/T(3)) where {T<:AbstractFloat}
    ng_total = nr + 2*NG
    nz_total = nz + 2*NG

    # Cell centers (include ghost layers)
    r = [(r_min + (i - NG - T(0.5)) * dr) for i in 1:ng_total]
    z = [(z_min + (j - NG - T(0.5)) * dz) for j in 1:nz_total]

    # r-face positions r_{i+1/2} (i = 0..ng_total gives ng_total+1 faces)
    r_face = [(r_min + (i - NG) * dr) for i in 0:ng_total]

    return CylGrid{T}(nr, nz, dr, dz, r_min, z_min, r, z, r_face, NG, gamma)
end

"""
    array_size(grid) → (NQ, nr+2NG, nz+2NG)

Total array size including ghost cells.
"""
@inline function array_size(grid::CylGrid)
    return NQ, grid.nr + 2*NG, grid.nz + 2*NG
end

"""
    interior_range(grid) → (ir, iz)

Index ranges for interior cells (excluding ghost layers).
"""
@inline function interior_range(grid::CylGrid)
    ir = NG+1 : NG+grid.nr
    iz = NG+1 : NG+grid.nz
    return ir, iz
end

# ---------------------------------------------------------------------------
# Geometric source terms (per cell at position r_i)
#
# Source terms arising from cylindrical geometry (CLAUDE_PISN.md §2.1):
#   S_r   =  (P + ρv_φ²) / r          r-momentum
#   S_z   =  0                          z-momentum
#   S_phi = -ρ v_r v_φ / r             φ-momentum
#   S_E   =  0 (no gravity Phase 1)
#   S_xi  =  0 (no burning Phase 1)

"""
    geom_source_r(U, r, P) → (s1..s7)

Cylindrical geometric source terms for cell with conserved state U,
cell-center radius r, and pressure P.
Returns (S[1]..S[7]).
"""
@inline function geom_source(U1::T, U2::T, U3::T, U4::T,
                              r::T, P::T) where {T}
    # Extract primitives needed for source terms
    rho  = U1
    vr   = U2 / rho
    vphi = U4 / rho

    s1 = zero(T)
    s2 = (P + rho * vphi^2) / r     # centrifugal + pressure gradient
    s3 = zero(T)
    s4 = -rho * vr * vphi / r        # angular momentum transport
    s5 = zero(T)                     # no gravity in Phase 1
    s6 = zero(T)
    s7 = zero(T)
    return s1, s2, s3, s4, s5, s6, s7
end

# ---------------------------------------------------------------------------
# CFL timestep
#
# Δt ≤ CFL × min(Δr, Δz) / max(|v_r| + cs, |v_z| + cs)
# over all interior cells.

"""
    cfl_dt(U, grid, cfl=0.5; gamma=5/3) → Δt [s]

Compute the CFL-limited timestep from the current conserved state U.
`gamma > 0`: ideal-gas sound speed cs = sqrt(γ P/ρ).
`gamma ≤ 0`: Stage 1 pair EOS; temperature is recovered via Newton iteration
             and cs is computed from the full EOS.
"""
function cfl_dt(U::AbstractArray{T,3}, grid::CylGrid{T},
                cfl::T=T(0.5);
                gamma::T=grid.gamma) where {T}
    ir, iz = interior_range(grid)
    dt_inv = zero(T)
    for j in iz, i in ir
        rho  = U[1, i, j]
        vr   = U[2, i, j] / rho
        vz   = U[3, i, j] / rho
        vphi = U[4, i, j] / rho
        rhoe = U[5, i, j] - T(0.5)*rho*(vr^2 + vz^2 + vphi^2)
        rhoe = max(rhoe, T(1e-30))

        if gamma > zero(T)
            P  = (gamma - one(T)) * rhoe
            P  = max(P, T(1e-30))
            cs = sqrt(gamma * P / rho)
        else
            # Stage 1 EOS: recover T from internal energy, then get cs
            xi_O  = max(U[6, i, j] / rho, zero(T))
            xi_Si = max(U[7, i, j] / rho, zero(T))
            temp  = temperature_from_energy(rho, rhoe, xi_O, xi_Si)
            cs    = sound_speed(rho, temp, xi_O, xi_Si)
        end

        dt_inv = max(dt_inv,
                     (abs(vr) + cs) / grid.dr,
                     (abs(vz) + cs) / grid.dz)
    end
    return cfl / dt_inv
end

# ---------------------------------------------------------------------------
# Positivity-preserving limiter on density
#
# Applied after each RK stage to prevent negative density (CLAUDE_PISN.md §1.4).

"""
    apply_floors!(U, rho_floor=1e-30, P_floor=1e-40; gamma=5/3)

Enforce density ≥ rho_floor and pressure ≥ P_floor (ideal gas) in-place.
Resets energy to maintain floor pressure when needed.
"""
function apply_floors!(U::AbstractArray{T,3},
                       rho_floor::T=T(1e-30),
                       P_floor::T=T(1e-40);
                       gamma::T=T(5)/T(3)) where {T}
    nr_g = size(U, 2)
    nz_g = size(U, 3)
    for j in 1:nz_g, i in 1:nr_g
        if U[1, i, j] < rho_floor
            # Reset to floor; zero velocity
            U[1, i, j] = rho_floor
            U[2, i, j] = zero(T)
            U[3, i, j] = zero(T)
            U[4, i, j] = zero(T)
            U[5, i, j] = P_floor / (gamma - one(T))
            U[6, i, j] = zero(T)
            U[7, i, j] = zero(T)
        else
            rho  = U[1, i, j]
            vr   = U[2, i, j] / rho
            vz   = U[3, i, j] / rho
            vphi = U[4, i, j] / rho
            rhoe = U[5, i, j] - T(0.5)*rho*(vr^2 + vz^2 + vphi^2)
            P    = (gamma - one(T)) * rhoe
            if P < P_floor
                rhoe_new = P_floor / (gamma - one(T))
                U[5, i, j] = rhoe_new + T(0.5)*rho*(vr^2 + vz^2 + vphi^2)
            end
            # Clamp composition to [0,1]
            U[6, i, j] = clamp(U[6, i, j], zero(T), rho)
            U[7, i, j] = clamp(U[7, i, j], zero(T), rho)
        end
    end
    return nothing
end
