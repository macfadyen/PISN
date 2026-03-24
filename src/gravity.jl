# Self-gravity: monopole + Legendre multipole expansion.
#
# CLAUDE_PISN.md §2.5 implementation.
#
# Decompose the gravitational potential as:
#   Φ(R,θ) = Σ_{l=0,2,4,6,8} Φ_l(R) P_l(cos θ)
#
# Monopole (l=0, dominant):
#   Φ_0(R) = -GM(R)/R     M(R) = 2π ∫∫_{r²+z²<R²} ρ r dr dz
#   This is computed by a radial mass integral.
#
# Multipole (l=2,4,6,8): each l-mode satisfies
#   d²Φ_l/dR² + (2/R) dΦ_l/dR - l(l+1)/R² Φ_l = 4πG δρ_l(R)
#
# where the density mode is:
#   δρ_l(R) = ∫₀^π ρ(R,θ) P_l(cosθ) sin(θ) dθ × (2l+1)/2
#            = (2l+1)/2 × (1/Δθ) ∫ ρ(r,z) P_l(z/R) dθ  [binned over θ at fixed R]
#
# Implementation strategy (CPU, called once per CFL step):
#   1. Build 1D radial grid in R = sqrt(r²+z²) with same spacing as Δr.
#   2. Bin cell masses into spherical shells (for monopole) and angular bins
#      (for multipoles).
#   3. Solve each l-mode ODE as a tridiagonal system.
#   4. Interpolate Φ(R,θ) onto the 2D grid.
#   5. Compute ∂Φ/∂r and ∂Φ/∂z at each cell (2nd-order centered differences).
#
# The gravitational source terms are added in the RHS kernel:
#   S[2] += -ρ ∂Φ/∂r
#   S[3] += -ρ ∂Φ/∂z
#   S[5] += -ρ (v_r ∂Φ/∂r + v_z ∂Φ/∂z)

# ---------------------------------------------------------------------------
# Legendre polynomials P_l(x) for l = 0,2,4,6,8

@inline P0(x::T) where T = one(T)
@inline P2(x::T) where T = (3*x^2 - 1)/2
@inline P4(x::T) where T = (35*x^4 - 30*x^2 + 3)/8
@inline P6(x::T) where T = (231*x^6 - 315*x^4 + 105*x^2 - 5)/16
@inline P8(x::T) where T = (6435*x^8 - 12012*x^6 + 6930*x^4 - 1260*x^2 + 35)/128

const L_MODES = [0, 2, 4, 6, 8]    # multipole orders included
const NL      = length(L_MODES)     # number of modes = 5

@inline function Pl(l::Int, x::T) where T
    l == 0 && return P0(x)
    l == 2 && return P2(x)
    l == 4 && return P4(x)
    l == 6 && return P6(x)
    l == 8 && return P8(x)
    return zero(T)
end

# ---------------------------------------------------------------------------
# GravityState

"""
    GravityState{T}

Container for the gravitational potential and its gradients.
Updated once per timestep by `update_gravity!`.
"""
mutable struct GravityState{T<:AbstractFloat}
    phi :: Array{T,2}   # gravitational potential φ[i,j] [erg/g] on full grid
    gr  :: Array{T,2}   # ∂Φ/∂r at each cell [erg/g/cm]
    gz  :: Array{T,2}   # ∂Φ/∂z at each cell [erg/g/cm]

    # 1D spherical radial grid (for shell integration)
    R_bins  :: Vector{T}   # bin centers R_k
    dR      :: T           # bin spacing
    nR      :: Int         # number of radial bins
end

"""
    GravityState(grid)

Allocate GravityState for the given CylGrid. Radial resolution matches Δr.
"""
function GravityState(grid::CylGrid{T}) where {T}
    nr_g = grid.nr + 2*NG
    nz_g = grid.nz + 2*NG

    # Radial bins covering [0, R_max] where R_max = sqrt(r_max² + z_max²)
    r_max = grid.r[nr_g]
    z_max = abs(grid.z[nz_g])
    R_max = sqrt(r_max^2 + z_max^2) * T(1.05)   # 5% margin
    dR    = min(grid.dr, grid.dz) / T(2)          # finer than grid spacing
    nR    = ceil(Int, R_max / dR) + 1
    R_bins = [(k - T(0.5)) * dR for k in 1:nR]

    return GravityState{T}(
        zeros(T, nr_g, nz_g),
        zeros(T, nr_g, nz_g),
        zeros(T, nr_g, nz_g),
        R_bins,
        dR,
        nR
    )
end

# ---------------------------------------------------------------------------
# update_gravity! — main entry point

"""
    update_gravity!(grav, U, grid)

Recompute the gravitational potential and gradients from the current density
field U[1,:,:]. Updates grav.phi, grav.gr, grav.gz in-place.

Uses monopole + l=2,4,6,8 Legendre multipoles (CLAUDE_PISN.md §2.5).
"""
function update_gravity!(grav::GravityState{T},
                          U::AbstractArray,
                          grid::CylGrid{T}) where {T}
    rho_cpu = Array(U[1, :, :])   # bring density to CPU
    _compute_gravity!(grav, rho_cpu, grid)
    return nothing
end

function _compute_gravity!(grav::GravityState{T},
                             rho::Array{T,2},
                             grid::CylGrid{T}) where {T}
    nR = grav.nR
    dR = grav.dR
    R_bins = grav.R_bins
    nr_g = grid.nr + 2*NG
    nz_g = grid.nz + 2*NG

    # -----------------------------------------------------------------------
    # 1. Bin density moments δρ_l(R) into radial shells.
    #
    # For each l-mode: δρ_l(R_k) = (2l+1)/2 × Σ_{cells in shell k} ρ P_l(cosθ) ΔΩ
    # where ΔΩ is the solid angle weight.
    #
    # Discrete: sum ρ(i,j) * P_l(cosθ_{ij}) * 2πr_i Δr Δz / (2π R_k² ΔR)
    # → δρ_l(R_k) = (2l+1) * [Σ_{shell k} ρ P_l(z/R) r Δr Δz] / (2 R_k² ΔR)

    delta_rho = zeros(T, NL, nR)   # (l-index, R-bin)
    vol_shell = zeros(T, nR)        # 4π R² ΔR for each bin

    for j in 1:nz_g, i in 1:nr_g
        r = grid.r[i]
        if r < zero(T); continue; end   # skip axis ghost cells (r<0 → negative dV)
        z = grid.z[j]
        R = sqrt(r^2 + z^2)
        if R < T(1e-10); continue; end

        k = floor(Int, R / dR) + 1
        k > nR && continue

        cosθ = z / R
        dV   = 2*T(π) * r * grid.dr * grid.dz    # cell volume (azimuthal integral)

        for (li, l) in enumerate(L_MODES)
            delta_rho[li, k] += rho[i, j] * Pl(l, cosθ) * dV
        end
        vol_shell[k] += dV
    end

    # Normalize: δρ_l → average density moment per shell
    for k in 1:nR
        V_shell = vol_shell[k]
        if V_shell > zero(T)
            for li in 1:NL
                delta_rho[li, k] /= V_shell
            end
        end
    end

    # -----------------------------------------------------------------------
    # 2. Monopole potential: Φ_0(R) = -G M(R) / R
    #
    # M(R) = Σ_{k' ≤ k} 4π R_k'^2 ΔR × δρ_0(R_k')
    # (but we have vol_shell already, so M(R) = Σ_{k'≤k} δρ_0(R_k') × vol_shell(k'))

    Phi_mono = zeros(T, nR)
    M_enclosed = zero(T)

    for k in 1:nR
        M_enclosed += delta_rho[1, k] * vol_shell[k]
        R_k = R_bins[k]
        if R_k > zero(T)
            Phi_mono[k] = -T(GNEWT) * M_enclosed / R_k
        end
    end

    # -----------------------------------------------------------------------
    # 3. Multipole potential: solve ODE for l=2,4,6,8.
    #
    # (1/R²) d/dR(R² dΦ_l/dR) - l(l+1)/R² Φ_l = 4πG δρ_l(R)
    #
    # Finite difference on uniform grid (cell-centered):
    # [Φ_{k+1} - 2Φ_k + Φ_{k-1}] / ΔR² + (2/R_k) [Φ_{k+1} - Φ_{k-1}]/(2ΔR)
    #   - l(l+1)/R_k² Φ_k = 4πG δρ_l(R_k)
    #
    # Rearranged to tridiagonal: a_k Φ_{k-1} + b_k Φ_k + c_k Φ_{k+1} = f_k
    # with BCs: Φ_l(R=0) = 0 (by regularity, l>0 modes vanish at origin)
    #           Φ_l(R_max) = 0 (decaying at large R, truncated)

    Phi_multi = zeros(T, NL, nR)   # multipole modes (li=1 → l=0 monopole, already done)

    for (li, l) in enumerate(L_MODES)
        l == 0 && continue   # skip monopole (done above)

        # Build tridiagonal system
        a = zeros(T, nR)
        b = zeros(T, nR)
        c = zeros(T, nR)
        f = zeros(T, nR)

        for k in 2:nR-1
            R_k = R_bins[k]
            a[k] = one(T)/dR^2 - one(T)/(R_k * dR)
            b[k] = -T(2)/dR^2 - l*(l+1)/R_k^2
            c[k] = one(T)/dR^2 + one(T)/(R_k * dR)
            f[k] = 4*T(π)*T(GNEWT) * delta_rho[li, k]
        end

        # Boundary conditions
        b[1]    = one(T);  c[1]    = zero(T);  f[1]    = zero(T)   # Φ_l(0) = 0
        a[nR]   = zero(T); b[nR]   = one(T);   f[nR]   = zero(T)   # Φ_l(R_max) = 0

        # Thomas algorithm (tridiagonal solve)
        Phi_multi[li, :] = _tridiagonal_solve(a, b, c, f, nR)
    end

    # -----------------------------------------------------------------------
    # 4. Assemble total potential on the 2D grid.
    #
    # Φ(r,z) = Σ_l Φ_l(R) P_l(cos θ)

    phi = grav.phi
    fill!(phi, zero(T))

    for j in 1:nz_g, i in 1:nr_g
        r = grid.r[i]
        z = grid.z[j]
        R = sqrt(r^2 + z^2)

        if R < T(1e-10)
            # At origin: only monopole contributes, = -G M_total / R → taken as limit
            k = 1
            phi[i, j] = Phi_mono[k]
            continue
        end

        k = floor(Int, R / dR) + 1
        k = clamp(k, 1, nR-1)

        # Linear interpolation in R
        frac = (R - R_bins[k]) / dR

        cosθ = z / R
        Phi_ij = Phi_mono[k] * (one(T)-frac) + Phi_mono[min(k+1,nR)] * frac

        for (li, l) in enumerate(L_MODES)
            l == 0 && continue
            Phi_l = Phi_multi[li, k] * (one(T)-frac) + Phi_multi[li, min(k+1,nR)] * frac
            Phi_ij += Phi_l * Pl(l, cosθ)
        end
        phi[i, j] = Phi_ij
    end

    # -----------------------------------------------------------------------
    # 5. Compute gradients ∂Φ/∂r and ∂Φ/∂z (2nd-order centered differences).

    gr = grav.gr
    gz = grav.gz

    for j in 2:nz_g-1, i in 2:nr_g-1
        gr[i, j] = (phi[i+1, j] - phi[i-1, j]) / (2*grid.dr)
        gz[i, j] = (phi[i, j+1] - phi[i, j-1]) / (2*grid.dz)
    end

    # One-sided at boundaries
    for j in 1:nz_g
        gr[1, j]    = (phi[2, j]   - phi[1, j])   / grid.dr
        gr[nr_g, j] = (phi[nr_g,j] - phi[nr_g-1,j]) / grid.dr
    end
    for i in 1:nr_g
        gz[i, 1]    = (phi[i, 2]   - phi[i, 1])   / grid.dz
        gz[i, nz_g] = (phi[i,nz_g] - phi[i,nz_g-1]) / grid.dz
    end

    return nothing
end

# ---------------------------------------------------------------------------
# Tridiagonal solver (Thomas algorithm)

"""
    _tridiagonal_solve(a, b, c, f, n) → x

Solve the tridiagonal system A x = f with sub-diagonal a, diagonal b,
super-diagonal c using the Thomas algorithm. O(n) in-place.
"""
function _tridiagonal_solve(a::Vector{T}, b::Vector{T},
                             c::Vector{T}, f::Vector{T}, n::Int) where {T}
    # Forward sweep
    c_prime = zeros(T, n)
    f_prime = zeros(T, n)
    c_prime[1] = c[1] / b[1]
    f_prime[1] = f[1] / b[1]
    for k in 2:n
        denom      = b[k] - a[k] * c_prime[k-1]
        c_prime[k] = c[k] / denom
        f_prime[k] = (f[k] - a[k] * f_prime[k-1]) / denom
    end
    # Back substitution
    x = zeros(T, n)
    x[n] = f_prime[n]
    for k in n-1:-1:1
        x[k] = f_prime[k] - c_prime[k] * x[k+1]
    end
    return x
end

# ---------------------------------------------------------------------------
# GPU kernel: apply gravitational source terms to dU.
#
# Source terms from CLAUDE_PISN.md §2.1 (gravity extension):
#   dU[2]/dt += -ρ ∂Φ/∂r
#   dU[3]/dt += -ρ ∂Φ/∂z
#   dU[5]/dt += -ρ (v_r ∂Φ/∂r + v_z ∂Φ/∂z)

@kernel function _gravity_source_ka!(dU, @Const(U), gr, gz, @Const(ng))
    ti, tj = @index(Global, NTuple)
    i = ng + ti
    j = ng + tj
    @inbounds begin
        rho  = U[1, i, j]
        vr   = U[2, i, j] / rho
        vz   = U[3, i, j] / rho
        g_r  = gr[i, j]
        g_z  = gz[i, j]
        dU[2, i, j] -= rho * g_r
        dU[3, i, j] -= rho * g_z
        dU[5, i, j] -= rho * (vr * g_r + vz * g_z)
    end
end

"""
    apply_gravity_source!(dU, U, grav, grid)

Add gravitational source terms -ρ∇Φ to the RHS array dU.
`grav.gr` and `grav.gz` must be up to date (call `update_gravity!` first).
"""
function apply_gravity_source!(dU::AbstractArray{T,3},
                                U::AbstractArray{T,3},
                                grav::GravityState{T},
                                grid::CylGrid{T}) where {T}
    backend = KA.get_backend(dU)
    # Copy gravity arrays to device if needed
    gr_dev = adapt(typeof(U[1:1,:,:]), reshape(grav.gr, 1, size(grav.gr)...))[1,:,:]
    gz_dev = adapt(typeof(U[1:1,:,:]), reshape(grav.gz, 1, size(grav.gz)...))[1,:,:]
    _gravity_source_ka!(backend, _WG2)(dU, U, gr_dev, gz_dev, NG;
                                       ndrange=(grid.nr, grid.nz))
    KA.synchronize(backend)
    return nothing
end
