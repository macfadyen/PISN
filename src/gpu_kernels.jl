# KernelAbstractions GPU kernels for 2D cylindrical WENO5-Z Euler.
#
# All kernels use @kernel and @index(Global, NTuple) — portable across
# CPU (threaded Julia), CUDA (A100 production), and Metal (M3 Max dev).
#
# Kernel organization:
#   _ghost_r_axis_ka!       ndrange (NG, nz+2NG)     axis BC at r=0
#   _ghost_r_outflow_ka!    ndrange (NG, nz+2NG)     outflow BC at r=r_max
#   _ghost_z_outflow_ka!    ndrange (nr+2NG, NG)     outflow BC at z=±z_max
#   _ghost_z_reflect_ka!    ndrange (nr+2NG, NG)     reflecting BC (equatorial plane)
#   _flux_r_ka!             ndrange (nr+1, nz)        r-direction WENO5-Z + HLLC fluxes
#   _flux_z_ka!             ndrange (nr, nz+1)        z-direction WENO5-Z + HLLC fluxes
#   _update_ka!             ndrange (nr, nz)           flux divergence + source terms
#   _apply_floors_ka!       ndrange (nr+2NG, nz+2NG)  density/pressure floors
#
# Workgroup sizes (CLAUDE_PISN.md §3):
#   2D stencil: (16, 16) = 256 threads — matches A100 warp geometry.
#
# Array layout: U[q, i, j]  q=1..7, i=1..nr+2NG, j=1..nz+2NG
#   Interior: i = NG+1..NG+nr, j = NG+1..NG+nz
#
# Ghost indexing (NG = 3):
#   Left ghost (r<0): i = 1..NG
#   Right ghost:      i = NG+nr+1..NG+nr+NG
#   Bottom ghost (z): j = 1..NG
#   Top ghost:        j = NG+nz+1..NG+nz+NG

import KernelAbstractions as KA
using KernelAbstractions: @kernel, @index, @Const

const _WG2 = (16, 16)   # default 2D workgroup: 256 threads

# ---------------------------------------------------------------------------
# Boundary conditions — ghost cell fill

# Axis (r = 0): reflecting with sign flip on v_r (index 2) and v_φ (index 4).
# Thread (k, j): k = 1..NG, j = 1..nz+2NG.
# Mirror: ghost cell at index k ↔ interior cell at index 2*NG + 2 - k.

@kernel function _ghost_r_axis_ka!(U, @Const(nr), @Const(ng))
    k, j = @index(Global, NTuple)
    mirror = 2*ng + 2 - k     # interior cell mirrored across axis
    @inbounds begin
        # Symmetric scalars
        U[1, k, j] =  U[1, mirror, j]   # ρ
        U[3, k, j] =  U[3, mirror, j]   # ρv_z
        U[5, k, j] =  U[5, mirror, j]   # E
        U[6, k, j] =  U[6, mirror, j]   # ρξ_O
        U[7, k, j] =  U[7, mirror, j]   # ρξ_Si
        # Anti-symmetric: v_r → -v_r, v_φ → -v_φ
        U[2, k, j] = -U[2, mirror, j]   # ρv_r
        U[4, k, j] = -U[4, mirror, j]   # ρv_φ
    end
end

# Outflow (zero-gradient extrapolation) at r = r_max.
# Thread (k, j): k = 1..NG (ghost layer beyond the right boundary).
# Ghost index: ng+nr+k; boundary interior: ng+nr.

@kernel function _ghost_r_outflow_ka!(U, @Const(nr), @Const(ng))
    k, j = @index(Global, NTuple)
    @inbounds for q in 1:7
        U[q, ng+nr+k, j] = U[q, ng+nr, j]
    end
end

# Outflow at z = z_max (top boundary).
# Thread (i, k): i = 1..nr+2NG, k = 1..NG.
# Ghost index: ng+nz+k; boundary interior: ng+nz.

@kernel function _ghost_z_top_outflow_ka!(U, @Const(nz), @Const(ng))
    i, k = @index(Global, NTuple)
    @inbounds for q in 1:7
        U[q, i, ng+nz+k] = U[q, i, ng+nz]
    end
end

# Outflow at z = z_min (bottom boundary) — for full-plane (-z_max, z_max).
# Thread (i, k): i = 1..nr+2NG, k = 1..NG.
# Ghost index: k; boundary interior: ng+1.

@kernel function _ghost_z_bot_outflow_ka!(U, @Const(ng))
    i, k = @index(Global, NTuple)
    @inbounds for q in 1:7
        U[q, i, k] = U[q, i, ng+1]
    end
end

# Reflecting at z = 0 (equatorial plane for half-plane simulation).
# Thread (i, k): i = 1..nr+2NG, k = 1..NG.
# Mirror: ghost at j=k ↔ interior at j = 2*ng+2-k.
# v_z (index 3) changes sign; all others symmetric.

@kernel function _ghost_z_equator_reflect_ka!(U, @Const(ng))
    i, k = @index(Global, NTuple)
    mirror = 2*ng + 2 - k
    @inbounds begin
        U[1, i, k] =  U[1, i, mirror]
        U[2, i, k] =  U[2, i, mirror]
        U[3, i, k] = -U[3, i, mirror]   # ρv_z flips sign
        U[4, i, k] =  U[4, i, mirror]
        U[5, i, k] =  U[5, i, mirror]
        U[6, i, k] =  U[6, i, mirror]
        U[7, i, k] =  U[7, i, mirror]
    end
end

# ---------------------------------------------------------------------------
# r-direction WENO5-Z + HLLC flux kernel
#
# Thread (ti, tj): ti = 1..nr+1, tj = 1..nz.
# Computes flux at r-interface (ng+ti-1, ng+tj), i.e., between cells
# i = ng+ti-1 and i = ng+ti.

@kernel function _flux_r_ka!(Fr, @Const(U), @Const(nr), @Const(nz),
                               @Const(ng), @Const(gamma))
    ti, tj = @index(Global, NTuple)
    i = ng + ti - 1    # left cell index of the interface
    j = ng + tj

    @inbounds begin
        # WENO5-Z reconstruction (component-wise in primitive variables)
        # Extract ρ stencil
        rhoL = weno5z_left( U[1,i-2,j], U[1,i-1,j], U[1,i,  j], U[1,i+1,j], U[1,i+2,j])
        rhoR = weno5z_right(U[1,i-1,j], U[1,i,  j], U[1,i+1,j], U[1,i+2,j], U[1,i+3,j])

        # v_r = ρv_r / ρ — reconstruct primitive v_r
        vrL = weno5z_left( U[2,i-2,j]/U[1,i-2,j], U[2,i-1,j]/U[1,i-1,j],
                           U[2,i,  j]/U[1,i,  j], U[2,i+1,j]/U[1,i+1,j],
                           U[2,i+2,j]/U[1,i+2,j])
        vrR = weno5z_right(U[2,i-1,j]/U[1,i-1,j], U[2,i,  j]/U[1,i,  j],
                           U[2,i+1,j]/U[1,i+1,j], U[2,i+2,j]/U[1,i+2,j],
                           U[2,i+3,j]/U[1,i+3,j])

        # v_z
        vzL = weno5z_left( U[3,i-2,j]/U[1,i-2,j], U[3,i-1,j]/U[1,i-1,j],
                           U[3,i,  j]/U[1,i,  j], U[3,i+1,j]/U[1,i+1,j],
                           U[3,i+2,j]/U[1,i+2,j])
        vzR = weno5z_right(U[3,i-1,j]/U[1,i-1,j], U[3,i,  j]/U[1,i,  j],
                           U[3,i+1,j]/U[1,i+1,j], U[3,i+2,j]/U[1,i+2,j],
                           U[3,i+3,j]/U[1,i+3,j])

        # v_φ
        vphiL = weno5z_left( U[4,i-2,j]/U[1,i-2,j], U[4,i-1,j]/U[1,i-1,j],
                             U[4,i,  j]/U[1,i,  j], U[4,i+1,j]/U[1,i+1,j],
                             U[4,i+2,j]/U[1,i+2,j])
        vphiR = weno5z_right(U[4,i-1,j]/U[1,i-1,j], U[4,i,  j]/U[1,i,  j],
                             U[4,i+1,j]/U[1,i+1,j], U[4,i+2,j]/U[1,i+2,j],
                             U[4,i+3,j]/U[1,i+3,j])

        # Pressure from energy: P = (γ-1)(E - ½ρv²)
        _γm1 = gamma - one(gamma)
        PL_cell(ii) = _γm1 * (U[5,ii,j] - typeof(gamma)(0.5)*U[1,ii,j]*
                     ((U[2,ii,j]/U[1,ii,j])^2 + (U[3,ii,j]/U[1,ii,j])^2 +
                      (U[4,ii,j]/U[1,ii,j])^2))
        PL_ = weno5z_left( PL_cell(i-2), PL_cell(i-1), PL_cell(i),
                           PL_cell(i+1), PL_cell(i+2))
        PR_ = weno5z_right(PL_cell(i-1), PL_cell(i),   PL_cell(i+1),
                           PL_cell(i+2), PL_cell(i+3))

        # ξ_O, ξ_Si
        xiOL  = weno5z_left( U[6,i-2,j]/U[1,i-2,j], U[6,i-1,j]/U[1,i-1,j],
                             U[6,i,  j]/U[1,i,  j], U[6,i+1,j]/U[1,i+1,j],
                             U[6,i+2,j]/U[1,i+2,j])
        xiOR  = weno5z_right(U[6,i-1,j]/U[1,i-1,j], U[6,i,  j]/U[1,i,  j],
                             U[6,i+1,j]/U[1,i+1,j], U[6,i+2,j]/U[1,i+2,j],
                             U[6,i+3,j]/U[1,i+3,j])
        xiSiL = weno5z_left( U[7,i-2,j]/U[1,i-2,j], U[7,i-1,j]/U[1,i-1,j],
                             U[7,i,  j]/U[1,i,  j], U[7,i+1,j]/U[1,i+1,j],
                             U[7,i+2,j]/U[1,i+2,j])
        xiSiR = weno5z_right(U[7,i-1,j]/U[1,i-1,j], U[7,i,  j]/U[1,i,  j],
                             U[7,i+1,j]/U[1,i+1,j], U[7,i+2,j]/U[1,i+2,j],
                             U[7,i+3,j]/U[1,i+3,j])

        # Energy at interface (reconstructed)
        EL = PL_ / _γm1 + typeof(gamma)(0.5)*rhoL*(vrL^2 + vzL^2 + vphiL^2)
        ER = PR_ / _γm1 + typeof(gamma)(0.5)*rhoR*(vrR^2 + vzR^2 + vphiR^2)

        # HLLC flux
        csL = sqrt(gamma * PL_ / rhoL)
        csR = sqrt(gamma * PR_ / rhoR)
        F1, F2, F3, F4, F5, F6, F7 = hllc_flux_r(
            rhoL, vrL, vzL, vphiL, PL_, EL, xiOL, xiSiL, csL,
            rhoR, vrR, vzR, vphiR, PR_, ER, xiOR, xiSiR, csR)

        Fr[1, i, j] = F1
        Fr[2, i, j] = F2
        Fr[3, i, j] = F3
        Fr[4, i, j] = F4
        Fr[5, i, j] = F5
        Fr[6, i, j] = F6
        Fr[7, i, j] = F7
    end
end

# ---------------------------------------------------------------------------
# z-direction WENO5-Z + HLLC flux kernel
#
# Thread (ti, tj): ti = 1..nr, tj = 1..nz+1.
# Computes flux at z-interface (ng+ti, ng+tj-1).

@kernel function _flux_z_ka!(Fz, @Const(U), @Const(nr), @Const(nz),
                               @Const(ng), @Const(gamma))
    ti, tj = @index(Global, NTuple)
    i = ng + ti
    j = ng + tj - 1    # bottom cell index of the interface

    @inbounds begin
        _γm1 = gamma - one(gamma)
        PC(ii, jj) = _γm1 * (U[5,ii,jj] - typeof(gamma)(0.5)*U[1,ii,jj]*
                    ((U[2,ii,jj]/U[1,ii,jj])^2 + (U[3,ii,jj]/U[1,ii,jj])^2 +
                     (U[4,ii,jj]/U[1,ii,jj])^2))

        rhoL = weno5z_left( U[1,i,j-2], U[1,i,j-1], U[1,i,j],   U[1,i,j+1], U[1,i,j+2])
        rhoR = weno5z_right(U[1,i,j-1], U[1,i,j],   U[1,i,j+1], U[1,i,j+2], U[1,i,j+3])

        vrL  = weno5z_left( U[2,i,j-2]/U[1,i,j-2], U[2,i,j-1]/U[1,i,j-1],
                            U[2,i,j  ]/U[1,i,j  ], U[2,i,j+1]/U[1,i,j+1],
                            U[2,i,j+2]/U[1,i,j+2])
        vrR  = weno5z_right(U[2,i,j-1]/U[1,i,j-1], U[2,i,j  ]/U[1,i,j  ],
                            U[2,i,j+1]/U[1,i,j+1], U[2,i,j+2]/U[1,i,j+2],
                            U[2,i,j+3]/U[1,i,j+3])

        vzL  = weno5z_left( U[3,i,j-2]/U[1,i,j-2], U[3,i,j-1]/U[1,i,j-1],
                            U[3,i,j  ]/U[1,i,j  ], U[3,i,j+1]/U[1,i,j+1],
                            U[3,i,j+2]/U[1,i,j+2])
        vzR  = weno5z_right(U[3,i,j-1]/U[1,i,j-1], U[3,i,j  ]/U[1,i,j  ],
                            U[3,i,j+1]/U[1,i,j+1], U[3,i,j+2]/U[1,i,j+2],
                            U[3,i,j+3]/U[1,i,j+3])

        vphiL = weno5z_left( U[4,i,j-2]/U[1,i,j-2], U[4,i,j-1]/U[1,i,j-1],
                             U[4,i,j  ]/U[1,i,j  ], U[4,i,j+1]/U[1,i,j+1],
                             U[4,i,j+2]/U[1,i,j+2])
        vphiR = weno5z_right(U[4,i,j-1]/U[1,i,j-1], U[4,i,j  ]/U[1,i,j  ],
                             U[4,i,j+1]/U[1,i,j+1], U[4,i,j+2]/U[1,i,j+2],
                             U[4,i,j+3]/U[1,i,j+3])

        PL_ = weno5z_left( PC(i,j-2), PC(i,j-1), PC(i,j),   PC(i,j+1), PC(i,j+2))
        PR_ = weno5z_right(PC(i,j-1), PC(i,j),   PC(i,j+1), PC(i,j+2), PC(i,j+3))

        xiOL  = weno5z_left( U[6,i,j-2]/U[1,i,j-2], U[6,i,j-1]/U[1,i,j-1],
                             U[6,i,j  ]/U[1,i,j  ], U[6,i,j+1]/U[1,i,j+1],
                             U[6,i,j+2]/U[1,i,j+2])
        xiOR  = weno5z_right(U[6,i,j-1]/U[1,i,j-1], U[6,i,j  ]/U[1,i,j  ],
                             U[6,i,j+1]/U[1,i,j+1], U[6,i,j+2]/U[1,i,j+2],
                             U[6,i,j+3]/U[1,i,j+3])
        xiSiL = weno5z_left( U[7,i,j-2]/U[1,i,j-2], U[7,i,j-1]/U[1,i,j-1],
                             U[7,i,j  ]/U[1,i,j  ], U[7,i,j+1]/U[1,i,j+1],
                             U[7,i,j+2]/U[1,i,j+2])
        xiSiR = weno5z_right(U[7,i,j-1]/U[1,i,j-1], U[7,i,j  ]/U[1,i,j  ],
                             U[7,i,j+1]/U[1,i,j+1], U[7,i,j+2]/U[1,i,j+2],
                             U[7,i,j+3]/U[1,i,j+3])

        EL = PL_ / _γm1 + typeof(gamma)(0.5)*rhoL*(vrL^2 + vzL^2 + vphiL^2)
        ER = PR_ / _γm1 + typeof(gamma)(0.5)*rhoR*(vrR^2 + vzR^2 + vphiR^2)

        csL = sqrt(gamma * PL_ / rhoL)
        csR = sqrt(gamma * PR_ / rhoR)
        F1, F2, F3, F4, F5, F6, F7 = hllc_flux_z(
            rhoL, vrL, vzL, vphiL, PL_, EL, xiOL, xiSiL, csL,
            rhoR, vrR, vzR, vphiR, PR_, ER, xiOR, xiSiR, csR)

        Fz[1, i, j] = F1
        Fz[2, i, j] = F2
        Fz[3, i, j] = F3
        Fz[4, i, j] = F4
        Fz[5, i, j] = F5
        Fz[6, i, j] = F6
        Fz[7, i, j] = F7
    end
end

# ---------------------------------------------------------------------------
# Flux divergence + geometric source terms update kernel
#
# dU/dt = L(U) where L is the spatial operator.
# Thread (ti, tj): ti = 1..nr, tj = 1..nz.
# Updates dU (RHS accumulator); does NOT overwrite U.

@kernel function _rhs_ka!(dU, @Const(U), @Const(Fr), @Const(Fz),
                            @Const(r_face), @Const(r_center),
                            @Const(nr), @Const(nz), @Const(ng),
                            @Const(dr), @Const(dz), @Const(gamma))
    ti, tj = @index(Global, NTuple)
    i = ng + ti
    j = ng + tj

    @inbounds begin
        # r-face radii for cylindrical weighting
        ri_half_p = r_face[i+1]    # r_{i+1/2}
        ri_half_m = r_face[i]      # r_{i-1/2}
        ri        = r_center[i]    # r_i (cell center)

        # Flux divergence
        for q in 1:7
            dU[q, i, j] = -(ri_half_p * Fr[q, i,   j] -
                             ri_half_m * Fr[q, i-1, j]) / (ri * dr) -
                            (Fz[q, i, j  ] - Fz[q, i, j-1]) / dz
        end

        # Cylindrical geometric source terms
        rho  = U[1, i, j]
        vr   = U[2, i, j] / rho
        vphi = U[4, i, j] / rho
        _γm1 = gamma - one(gamma)
        P    = _γm1 * (U[5, i, j] - typeof(gamma)(0.5)*rho*(vr^2 +
               (U[3,i,j]/rho)^2 + vphi^2))

        dU[2, i, j] += (P + rho * vphi^2) / ri
        dU[4, i, j] -= rho * vr * vphi / ri
    end
end

# ---------------------------------------------------------------------------
# Positivity floor kernel (applied after each RK stage)

@kernel function _apply_floors_ka!(U, @Const(rho_floor), @Const(P_floor),
                                    @Const(gamma))
    i, j = @index(Global, NTuple)
    @inbounds begin
        rho = U[1, i, j]
        if rho < rho_floor
            U[1, i, j] = rho_floor
            U[2, i, j] = zero(rho_floor)
            U[3, i, j] = zero(rho_floor)
            U[4, i, j] = zero(rho_floor)
            U[5, i, j] = P_floor / (gamma - one(gamma))
            U[6, i, j] = zero(rho_floor)
            U[7, i, j] = zero(rho_floor)
        else
            vr   = U[2, i, j] / rho
            vz   = U[3, i, j] / rho
            vphi = U[4, i, j] / rho
            rhoe = U[5, i, j] - typeof(gamma)(0.5)*rho*(vr^2 + vz^2 + vphi^2)
            P    = (gamma - one(gamma)) * rhoe
            if P < P_floor
                rhoe_new = P_floor / (gamma - one(gamma))
                U[5, i, j] = rhoe_new + typeof(gamma)(0.5)*rho*(vr^2 + vz^2 + vphi^2)
            end
            U[6, i, j] = min(max(U[6, i, j], zero(gamma)), rho)
            U[7, i, j] = min(max(U[7, i, j], zero(gamma)), rho)
        end
    end
end

# ---------------------------------------------------------------------------
# High-level GPU-portable step: compute spatial RHS L(U) into dU.
#
# This function dispatches all kernels and handles both CPU and GPU backends.

"""
    compute_rhs!(dU, U, Fr, Fz, grid, gamma)

Compute the spatial RHS L(U) of the cylindrical WENO5-Z Euler equations into dU.
`Fr` and `Fz` are pre-allocated flux buffers.
All arrays must be on the same backend (CPU Array or CuArray, etc.).
"""
function compute_rhs!(dU::AbstractArray{T,3}, U::AbstractArray{T,3},
                      Fr::AbstractArray{T,3}, Fz::AbstractArray{T,3},
                      grid::CylGrid{T}, gamma::T) where {T}
    backend = KA.get_backend(U)
    nr, nz = grid.nr, grid.nz
    ng = NG

    # r-direction fluxes: nr+1 interfaces × nz cells
    _flux_r_ka!(backend, _WG2)(Fr, U, nr, nz, ng, gamma;
                                ndrange=(nr+1, nz))
    KA.synchronize(backend)

    # z-direction fluxes: nr cells × nz+1 interfaces
    _flux_z_ka!(backend, _WG2)(Fz, U, nr, nz, ng, gamma;
                                ndrange=(nr, nz+1))
    KA.synchronize(backend)

    # RHS = divergence + sources
    r_face   = adapt(typeof(U), grid.r_face)
    r_center = adapt(typeof(U), grid.r)
    _rhs_ka!(backend, _WG2)(dU, U, Fr, Fz, r_face, r_center,
                             nr, nz, ng, grid.dr, grid.dz, gamma;
                             ndrange=(nr, nz))
    KA.synchronize(backend)
    return nothing
end
