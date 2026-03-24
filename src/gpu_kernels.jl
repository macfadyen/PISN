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
#   _rhs_ka!                ndrange (nr, nz)           flux divergence + source terms
#   _apply_floors_ka!       ndrange (nr+2NG, nz+2NG)  density/pressure floors
#
# Phase 2: flux kernels take the primitive array W (NQW=9 components) computed
# by update_primitives!.  W must be up-to-date before calling compute_rhs!.
#
# Workgroup sizes (CLAUDE_PISN.md §3):
#   2D stencil: (16, 16) = 256 threads — matches A100 warp geometry.
#
# Array layout: U[q, i, j]  q=1..7, i=1..nr+2NG, j=1..nz+2NG
#   Interior: i = NG+1..NG+nr, j = NG+1..NG+nz
#
# Primitive array W[q, i, j], q=1..NQW=9:
#   W[1]=ρ  W[2]=vr  W[3]=vz  W[4]=vphi  W[5]=P
#   W[6]=ξO  W[7]=ξSi  W[8]=cs  W[9]=T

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
#
# Reads all primitives from W (must be up-to-date).
# For ideal gas (gamma > 0): E from P/(γ-1) + ½ρv².
# For Stage 1 EOS (gamma ≤ 0): E from internal_energy_density + ½ρv².

@kernel function _flux_r_ka!(Fr, @Const(W), @Const(nr), @Const(nz),
                               @Const(ng), @Const(gamma))
    ti, tj = @index(Global, NTuple)
    i = ng + ti - 1    # left cell index of the interface
    j = ng + tj

    @inbounds begin
        # WENO5-Z reconstruction from primitive variables in W
        rhoL = weno5z_left( W[1,i-2,j], W[1,i-1,j], W[1,i,  j], W[1,i+1,j], W[1,i+2,j])
        rhoR = weno5z_right(W[1,i-1,j], W[1,i,  j], W[1,i+1,j], W[1,i+2,j], W[1,i+3,j])

        vrL  = weno5z_left( W[2,i-2,j], W[2,i-1,j], W[2,i,  j], W[2,i+1,j], W[2,i+2,j])
        vrR  = weno5z_right(W[2,i-1,j], W[2,i,  j], W[2,i+1,j], W[2,i+2,j], W[2,i+3,j])

        vzL  = weno5z_left( W[3,i-2,j], W[3,i-1,j], W[3,i,  j], W[3,i+1,j], W[3,i+2,j])
        vzR  = weno5z_right(W[3,i-1,j], W[3,i,  j], W[3,i+1,j], W[3,i+2,j], W[3,i+3,j])

        vphiL = weno5z_left( W[4,i-2,j], W[4,i-1,j], W[4,i,  j], W[4,i+1,j], W[4,i+2,j])
        vphiR = weno5z_right(W[4,i-1,j], W[4,i,  j], W[4,i+1,j], W[4,i+2,j], W[4,i+3,j])

        PL_  = weno5z_left( W[5,i-2,j], W[5,i-1,j], W[5,i,  j], W[5,i+1,j], W[5,i+2,j])
        PR_  = weno5z_right(W[5,i-1,j], W[5,i,  j], W[5,i+1,j], W[5,i+2,j], W[5,i+3,j])

        xiOL  = weno5z_left( W[6,i-2,j], W[6,i-1,j], W[6,i,  j], W[6,i+1,j], W[6,i+2,j])
        xiOR  = weno5z_right(W[6,i-1,j], W[6,i,  j], W[6,i+1,j], W[6,i+2,j], W[6,i+3,j])

        xiSiL = weno5z_left( W[7,i-2,j], W[7,i-1,j], W[7,i,  j], W[7,i+1,j], W[7,i+2,j])
        xiSiR = weno5z_right(W[7,i-1,j], W[7,i,  j], W[7,i+1,j], W[7,i+2,j], W[7,i+3,j])

        # Sound speed from W[8] (EOS-consistent cs computed by update_primitives!)
        csL  = weno5z_left( W[8,i-2,j], W[8,i-1,j], W[8,i,  j], W[8,i+1,j], W[8,i+2,j])
        csR  = weno5z_right(W[8,i-1,j], W[8,i,  j], W[8,i+1,j], W[8,i+2,j], W[8,i+3,j])

        # Kinetic energy at reconstructed interface state
        ke_L = typeof(gamma)(0.5) * rhoL * (vrL^2 + vzL^2 + vphiL^2)
        ke_R = typeof(gamma)(0.5) * rhoR * (vrR^2 + vzR^2 + vphiR^2)

        # Total energy at interface (EOS-consistent)
        if gamma > zero(gamma)
            # Ideal gas: E = P/(γ-1) + ½ρv²
            EL = PL_ / (gamma - one(gamma)) + ke_L
            ER = PR_ / (gamma - one(gamma)) + ke_R
        else
            # Stage 1 EOS: E = ρe(ρ,T,ξ) + ½ρv²
            TL_ = weno5z_left( W[9,i-2,j], W[9,i-1,j], W[9,i,  j], W[9,i+1,j], W[9,i+2,j])
            TR_ = weno5z_right(W[9,i-1,j], W[9,i,  j], W[9,i+1,j], W[9,i+2,j], W[9,i+3,j])
            EL  = internal_energy_density(rhoL, TL_, xiOL, xiSiL) + ke_L
            ER  = internal_energy_density(rhoR, TR_, xiOR, xiSiR) + ke_R
        end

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

@kernel function _flux_z_ka!(Fz, @Const(W), @Const(nr), @Const(nz),
                               @Const(ng), @Const(gamma))
    ti, tj = @index(Global, NTuple)
    i = ng + ti
    j = ng + tj - 1    # bottom cell index of the interface

    @inbounds begin
        rhoL = weno5z_left( W[1,i,j-2], W[1,i,j-1], W[1,i,j],   W[1,i,j+1], W[1,i,j+2])
        rhoR = weno5z_right(W[1,i,j-1], W[1,i,j],   W[1,i,j+1], W[1,i,j+2], W[1,i,j+3])

        vrL  = weno5z_left( W[2,i,j-2], W[2,i,j-1], W[2,i,j],   W[2,i,j+1], W[2,i,j+2])
        vrR  = weno5z_right(W[2,i,j-1], W[2,i,j],   W[2,i,j+1], W[2,i,j+2], W[2,i,j+3])

        vzL  = weno5z_left( W[3,i,j-2], W[3,i,j-1], W[3,i,j],   W[3,i,j+1], W[3,i,j+2])
        vzR  = weno5z_right(W[3,i,j-1], W[3,i,j],   W[3,i,j+1], W[3,i,j+2], W[3,i,j+3])

        vphiL = weno5z_left( W[4,i,j-2], W[4,i,j-1], W[4,i,j],   W[4,i,j+1], W[4,i,j+2])
        vphiR = weno5z_right(W[4,i,j-1], W[4,i,j],   W[4,i,j+1], W[4,i,j+2], W[4,i,j+3])

        PL_  = weno5z_left( W[5,i,j-2], W[5,i,j-1], W[5,i,j],   W[5,i,j+1], W[5,i,j+2])
        PR_  = weno5z_right(W[5,i,j-1], W[5,i,j],   W[5,i,j+1], W[5,i,j+2], W[5,i,j+3])

        xiOL  = weno5z_left( W[6,i,j-2], W[6,i,j-1], W[6,i,j],   W[6,i,j+1], W[6,i,j+2])
        xiOR  = weno5z_right(W[6,i,j-1], W[6,i,j],   W[6,i,j+1], W[6,i,j+2], W[6,i,j+3])

        xiSiL = weno5z_left( W[7,i,j-2], W[7,i,j-1], W[7,i,j],   W[7,i,j+1], W[7,i,j+2])
        xiSiR = weno5z_right(W[7,i,j-1], W[7,i,j],   W[7,i,j+1], W[7,i,j+2], W[7,i,j+3])

        csL  = weno5z_left( W[8,i,j-2], W[8,i,j-1], W[8,i,j],   W[8,i,j+1], W[8,i,j+2])
        csR  = weno5z_right(W[8,i,j-1], W[8,i,j],   W[8,i,j+1], W[8,i,j+2], W[8,i,j+3])

        ke_L = typeof(gamma)(0.5) * rhoL * (vrL^2 + vzL^2 + vphiL^2)
        ke_R = typeof(gamma)(0.5) * rhoR * (vrR^2 + vzR^2 + vphiR^2)

        if gamma > zero(gamma)
            EL = PL_ / (gamma - one(gamma)) + ke_L
            ER = PR_ / (gamma - one(gamma)) + ke_R
        else
            TL_ = weno5z_left( W[9,i,j-2], W[9,i,j-1], W[9,i,j],   W[9,i,j+1], W[9,i,j+2])
            TR_ = weno5z_right(W[9,i,j-1], W[9,i,j],   W[9,i,j+1], W[9,i,j+2], W[9,i,j+3])
            EL  = internal_energy_density(rhoL, TL_, xiOL, xiSiL) + ke_L
            ER  = internal_energy_density(rhoR, TR_, xiOR, xiSiR) + ke_R
        end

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
# Reads P from W[5] (pre-computed by update_primitives!).

@kernel function _rhs_ka!(dU, @Const(U), @Const(W), @Const(Fr), @Const(Fz),
                            @Const(r_face), @Const(r_center),
                            @Const(nr), @Const(nz), @Const(ng),
                            @Const(dr), @Const(dz))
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

        # Cylindrical geometric source terms: read P from primitive array
        rho  = U[1, i, j]
        vr   = U[2, i, j] / rho
        vphi = U[4, i, j] / rho
        P    = W[5, i, j]   # from update_primitives! (Stage 1 or ideal-gas EOS)

        dU[2, i, j] += (P + rho * vphi^2) / ri
        dU[4, i, j] -= rho * vr * vphi / ri
    end
end

# ---------------------------------------------------------------------------
# Positivity floor kernel (applied after each RK stage)
#
# For ideal gas (gamma > 0): enforce both density and pressure floors.
# For Stage 1 EOS (gamma ≤ 0): enforce density floor only; EOS Newton solver
# is robust at low energy, so a pressure floor is not applied.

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
            if gamma > zero(gamma)
                U[5, i, j] = P_floor / (gamma - one(gamma))
            end
            U[6, i, j] = zero(rho_floor)
            U[7, i, j] = zero(rho_floor)
        elseif gamma > zero(gamma)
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
# W must be up-to-date (call update_primitives! before compute_rhs!).

"""
    compute_rhs!(dU, U, W, Fr, Fz, grid, gamma)

Compute the spatial RHS L(U) of the cylindrical WENO5-Z Euler equations into dU.
`W` is the primitive variable array (NQW=9 components), pre-computed by
`update_primitives!`.  `Fr` and `Fz` are pre-allocated flux buffers.
All arrays must be on the same backend (CPU Array or CuArray, etc.).
"""
function compute_rhs!(dU::AbstractArray{T,3}, U::AbstractArray{T,3},
                      W::AbstractArray{T,3},
                      Fr::AbstractArray{T,3}, Fz::AbstractArray{T,3},
                      grid::CylGrid{T}, gamma::T) where {T}
    backend = KA.get_backend(U)
    nr, nz = grid.nr, grid.nz
    ng = NG

    # r-direction fluxes: nr+1 interfaces × nz cells
    _flux_r_ka!(backend, _WG2)(Fr, W, nr, nz, ng, gamma;
                                ndrange=(nr+1, nz))
    KA.synchronize(backend)

    # z-direction fluxes: nr cells × nz+1 interfaces
    _flux_z_ka!(backend, _WG2)(Fz, W, nr, nz, ng, gamma;
                                ndrange=(nr, nz+1))
    KA.synchronize(backend)

    # RHS = divergence + sources (reads P from W)
    r_face   = adapt(typeof(U), grid.r_face)
    r_center = adapt(typeof(U), grid.r)
    _rhs_ka!(backend, _WG2)(dU, U, W, Fr, Fz, r_face, r_center,
                             nr, nz, ng, grid.dr, grid.dz;
                             ndrange=(nr, nz))
    KA.synchronize(backend)
    return nothing
end
