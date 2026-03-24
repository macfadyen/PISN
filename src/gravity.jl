# Self-gravity module — Phase 2 implementation.
#
# CLAUDE_PISN.md §2.5: Monopole + Legendre multipole expansion.
#
# Phase 1: stub only (gravity = 0). Gravity source terms are added to the
# RHS in the divergence kernel; they are zero here.
#
# Phase 2 will implement:
#   1. Monopole potential: Φ_0(R) = -G M(R) / R
#      where M(R) = 2π ∫∫_{r²+z²<R²} ρ r dr dz  (mass inside sphere of radius R)
#   2. Multipole corrections: Φ_l(R) P_l(cos θ) for l = 0,2,4,6,8
#      Each mode satisfies a 1D ODE in R solved as a tridiagonal system.
#
# The gravitational source terms are:
#   S_{ρv_r} += -ρ ∂Φ/∂r
#   S_{ρv_z} += -ρ ∂Φ/∂z
#   S_E      += -ρ (v_r ∂Φ/∂r + v_z ∂Φ/∂z)

"""
    GravityState{T}

Container for the gravitational potential on the 2D grid.
Phase 1: zeroed placeholder.
Phase 2: filled by `update_gravity!`.
"""
mutable struct GravityState{T<:AbstractFloat}
    phi :: Array{T,2}   # gravitational potential [erg/g] on (nr+2NG) × (nz+2NG) grid
    gr  :: Array{T,2}   # ∂Φ/∂r  (r-component of gravity)
    gz  :: Array{T,2}   # ∂Φ/∂z  (z-component of gravity)
end

"""
    GravityState(grid)

Allocate a zeroed GravityState for the given grid.
"""
function GravityState(grid::CylGrid{T}) where {T}
    nr_g = grid.nr + 2*NG
    nz_g = grid.nz + 2*NG
    return GravityState{T}(zeros(T, nr_g, nz_g),
                            zeros(T, nr_g, nz_g),
                            zeros(T, nr_g, nz_g))
end

"""
    update_gravity!(grav, U, grid)

Recompute the gravitational potential from the current density field U[1,:,:].
Phase 1: no-op (gravity remains zero).
Phase 2: compute monopole + l=2,4,6,8 multipoles.
"""
function update_gravity!(grav::GravityState{T},
                          U::AbstractArray{T,3},
                          grid::CylGrid{T}) where {T}
    # Phase 1: gravity is zero — nothing to do.
    # TODO Phase 2: implement monopole + multipole expansion.
    return nothing
end
