# Initial conditions for Phase 1 test problems.
#
# All ICs return an Array{Float64,3} of size (NQ, nr+2NG, nz+2NG)
# with ghost cells pre-filled (call fill_ghosts! afterward for consistency).
#
# Tests implemented (CLAUDE_PISN.md §5, Phase 1):
#   1. Sod shock tube in r-direction (1d-equivalent, constant z)
#   2. Sod shock tube in z-direction (1d-equivalent, constant r)
#   3. Sedov blast wave (cylindrical 2D, point explosion at r=z=0)
#   4. Rayleigh-Taylor instability (two-layer, single-mode perturbation)
#   5. Rotating polytrope (uniform rotation, tests v_φ equation)
#   6. Smooth advection (sine wave, for convergence testing)

# ---------------------------------------------------------------------------
# 1. Sod shock tube in r-direction
#
# Initial discontinuity at r = r_disc.
# Left state: ρ=1, v=0, P=1.  Right state: ρ=0.125, v=0, P=0.1.
# Standard Sod test (Toro 2009, Table 4.1).

"""
    sod_r_ic(grid; r_disc=nothing, gamma=5/3) → U

1D Sod shock tube along r at r=r_disc (default: r_max/2).
v_z = v_φ = 0, composition ξ_O = ξ_Si = 0.
"""
function sod_r_ic(grid::CylGrid{T};
                  r_disc::Union{T,Nothing}=nothing,
                  gamma::T=grid.gamma) where {T}
    nr, nz = grid.nr, grid.nz
    nr_g, nz_g = nr + 2*NG, nz + 2*NG
    U = zeros(T, NQ, nr_g, nz_g)

    r_disc_ = r_disc === nothing ? (grid.r_min + grid.nr * grid.dr) / 2 : r_disc

    for j in 1:nz_g, i in 1:nr_g
        r = grid.r[i]
        if r <= r_disc_
            ρ, P = T(1.0), T(1.0)
        else
            ρ, P = T(0.125), T(0.1)
        end
        U[:, i, j] .= ideal_prim_to_cons(ρ, zero(T), zero(T), zero(T), P; gamma=gamma)
    end
    return U
end

# ---------------------------------------------------------------------------
# 2. Sod shock tube in z-direction

"""
    sod_z_ic(grid; z_disc=0.0, gamma=5/3) → U

1D Sod shock tube along z at z=z_disc (default: 0).
"""
function sod_z_ic(grid::CylGrid{T};
                  z_disc::T=zero(T),
                  gamma::T=grid.gamma) where {T}
    nr, nz = grid.nr, grid.nz
    nr_g, nz_g = nr + 2*NG, nz + 2*NG
    U = zeros(T, NQ, nr_g, nz_g)

    for j in 1:nz_g, i in 1:nr_g
        z = grid.z[j]
        if z <= z_disc
            ρ, P = T(1.0), T(1.0)
        else
            ρ, P = T(0.125), T(0.1)
        end
        U[:, i, j] .= ideal_prim_to_cons(ρ, zero(T), zero(T), zero(T), P; gamma=gamma)
    end
    return U
end

# ---------------------------------------------------------------------------
# 3. Sedov blast wave in 2D cylindrical
#
# Point explosion at r = z = 0: deposit energy E_tot into the single cell
# nearest to the origin. Background: ρ = 1, v = 0, P = P_bg (tiny).
# Self-similar solution: shock radius R_s(t) = (E_tot / ρ₀)^(1/5) × t^(2/5).
# In 2D cylindrical geometry the exponent is 2/(2+d) = 2/4 = 1/2 for d=2 (planar)
# but for a point explosion in 3D with azimuthal symmetry it is R ∝ t^(2/5).

"""
    sedov_ic(grid; E_tot=1.0, rho_bg=1.0, P_bg=1e-5, gamma=5/3) → U

Sedov-Taylor blast wave IC. Deposits E_tot in the cell closest to the origin.
"""
function sedov_ic(grid::CylGrid{T};
                  E_tot::T=one(T),
                  rho_bg::T=one(T),
                  P_bg::T=T(1e-5),
                  gamma::T=grid.gamma) where {T}
    nr, nz = grid.nr, grid.nz
    nr_g, nz_g = nr + 2*NG, nz + 2*NG
    U = zeros(T, NQ, nr_g, nz_g)

    # Background state
    for j in 1:nz_g, i in 1:nr_g
        U[:, i, j] .= ideal_prim_to_cons(rho_bg, zero(T), zero(T), zero(T), P_bg; gamma=gamma)
    end

    # Energy deposition in cell at (r~0, z~0)
    # Find cell nearest to origin
    i0 = NG + 1   # first interior r-cell (r ≈ dr/2)
    j0 = NG + 1   # first interior z-cell (z ≈ dz/2 or nearest to 0)
    # For the equatorial half-plane (z_min=0), j0=NG+1 is closest to equator
    # Find j closest to z=0
    z_arr = grid.z[NG+1:NG+nz]
    j0 = NG + argmin(abs.(z_arr))

    # Cell volume (cylindrical) for energy deposit
    r_i = grid.r[i0]
    V_cell = 2 * T(π) * r_i * grid.dr * grid.dz   # 2π r Δr Δz
    V_cell = max(V_cell, grid.dr^2 * grid.dz)        # avoid zero at r=0

    E_deposit = E_tot / V_cell
    U[5, i0, j0] += E_deposit

    return U
end

# ---------------------------------------------------------------------------
# 4. Rayleigh-Taylor instability
#
# Two-layer fluid in a gravitational field g (pointing in -z direction).
# Heavy fluid (ρ_H) on top (z > 0), light fluid (ρ_L) below (z < 0).
# Hydrostatic equilibrium + single-mode perturbation.
# Growth rate: ω = sqrt(k * g * A) where A = (ρ_H - ρ_L)/(ρ_H + ρ_L) (Atwood number).
# Reference: CLAUDE_PISN.md §5, Task 1k.

"""
    rt_ic(grid; rho_H=2.0, rho_L=1.0, grav_z=-0.1,
          k_mode=2π/L_r, delta=0.001, gamma=5/3) → (U, g_z)

Rayleigh-Taylor instability initial conditions.
Heavy fluid (rho_H) above z=0, light fluid (rho_L) below.
Single-mode sinusoidal perturbation of amplitude `delta` in v_z.
Returns (U, g_z) where g_z is the gravitational acceleration (< 0).
"""
function rt_ic(grid::CylGrid{T};
               rho_H::T=T(2.0),
               rho_L::T=T(1.0),
               grav_z::T=T(-0.1),
               k_mode::Union{T,Nothing}=nothing,
               delta::T=T(0.001),
               gamma::T=grid.gamma) where {T}
    nr, nz = grid.nr, grid.nz
    nr_g, nz_g = nr + 2*NG, nz + 2*NG
    U = zeros(T, NQ, nr_g, nz_g)

    # Default wavenumber: one full wave across r_max
    r_max  = grid.r_min + grid.nr * grid.dr
    k_mode_ = k_mode === nothing ? T(2π) / r_max : k_mode
    g_z    = grav_z   # g_z < 0 → gravity points in -z direction

    # Hydrostatic pressure: dP/dz = ρ g_z → P(z) = P_0 - ρ g_z (downward integration)
    # Set P at z=0 to 1.0 (nominal).
    P0 = one(T)

    for j in 1:nz_g, i in 1:nr_g
        r = grid.r[i]
        z = grid.z[j]
        rho = z >= zero(T) ? rho_H : rho_L
        # Hydrostatic: P decreases going up (g_z < 0, rho * g_z < 0, P increases downward)
        P   = P0 + rho * abs(g_z) * z   # P = P0 - rho * g_z * z  (g_z < 0)
        P   = max(P, T(1e-10))

        # Perturbation: v_z = delta * cos(k r)
        vz  = delta * cos(k_mode_ * r)
        U[:, i, j] .= ideal_prim_to_cons(rho, zero(T), vz, zero(T), P; gamma=gamma)
    end
    return U, g_z
end

# ---------------------------------------------------------------------------
# 5. Rotating equilibrium polytrope
#
# Uniformly rotating polytrope in (r,z) for testing the v_φ equation.
# Initial conditions: ρ(r,z) from a spherically symmetric polytrope of index n=3/2,
# with v_φ = Ω r (solid-body rotation), v_r = v_z = 0.
# Should remain in equilibrium (up to centrifugal distortion) for several dynamical times.

"""
    rotating_polytrope_ic(grid; M_star=2e33, R_star=7e10, Omega=0.0,
                           n_poly=1.5, gamma=5/3) → U

Uniformly rotating polytrope IC. M_star [g], R_star [cm], Omega [rad/s] (rotation rate).
Density profile from the Lane-Emden n=3/2 polytrope (numerical table embedded).
For the exact equilibrium, oblateness from rotation is neglected (spherical mapping).
"""
function rotating_polytrope_ic(grid::CylGrid{T};
                                 M_star::T=T(2e33),
                                 R_star::T=T(7e10),
                                 Omega::T=zero(T),
                                 n_poly::T=T(1.5),
                                 gamma::T=grid.gamma) where {T}
    nr, nz = grid.nr, grid.nz
    nr_g, nz_g = nr + 2*NG, nz + 2*NG
    U = zeros(T, NQ, nr_g, nz_g)

    # Central density from polytrope normalization
    # For n=1.5, Lane-Emden solution: ξ_1 ≈ 3.6538, θ'(ξ_1) ≈ -0.2033
    xi1    = T(3.6538)
    dtheta_xi1 = T(-0.2033)
    alpha  = R_star / xi1                         # scale length
    rho_c  = -M_star / (4 * T(π) * alpha^3 * xi1^2 * dtheta_xi1)  # central density
    K_poly = one(T)   # polytropic constant (sets pressure scale)

    # K is determined from the polytrope: P = K ρ^γ
    # For n=1.5, γ = 1 + 1/n = 5/3 ✓
    P_c   = K_poly * rho_c^gamma   # central pressure (rescaled by K)
    # We want P_c to correspond to realistic stellar values; normalize K
    # so the sound crossing time equals the free-fall time (rough equilibrium).
    # For tests, we just set K=1 and scale accordingly.

    # Simpler approach: use the polytrope θ(ξ) numerically for n=1.5
    # θ is the dimensionless temperature, ρ = ρ_c θ^n = ρ_c θ^1.5
    # Use a simple recursion / analytic approximation for the interior:
    # For demonstration, use Gaussian profile approximation for n=1.5:
    # θ(ξ) ≈ 1 - ξ²/6 + ...  (small ξ expansion)
    # More accurate: solve Lane-Emden numerically (simple RK4 embedded here)

    function lane_emden_theta(xi_arr::Vector{T}) where T
        # RK4 integration of Lane-Emden n=1.5
        # θ'' + (2/ξ) θ' + θ^n = 0,  θ(0)=1, θ'(0)=0
        theta = ones(T, length(xi_arr))
        dtheta = zeros(T, length(xi_arr))
        xi_prev = zero(T)
        t_prev, dt_prev = one(T), zero(T)

        for k in 2:length(xi_arr)
            xi_k = xi_arr[k]
            h = xi_k - xi_prev
            # Simple second-order update (Euler-Cromer)
            t_k  = t_prev + h * dt_prev
            t_k  = max(t_k, zero(T))
            if xi_prev > T(1e-6)
                d2t = -(2/xi_prev)*dt_prev - t_prev^T(1.5)
                dt_k = dt_prev + h * d2t
            else
                dt_k = dt_prev
            end
            theta[k]  = max(t_k, zero(T))
            dtheta[k] = dt_k
            t_prev  = theta[k]
            dt_prev = dtheta[k]
            xi_prev = xi_k
        end
        return theta
    end

    # Sample Lane-Emden on fine grid
    n_pts   = 1000
    xi_grid = collect(LinRange(T(1e-6), T(xi1 * 1.01), n_pts))
    theta   = lane_emden_theta(xi_grid)

    # Interpolate θ at arbitrary ξ
    function theta_at(xi::T) where T
        xi = min(xi, T(xi1))
        idx = searchsortedfirst(xi_grid, xi)
        idx = clamp(idx, 2, n_pts)
        frac = (xi - xi_grid[idx-1]) / (xi_grid[idx] - xi_grid[idx-1])
        return theta[idx-1] * (one(T) - frac) + theta[idx] * frac
    end

    P_central = rho_c * GNEWT * M_star / (alpha * xi1^2 * abs(dtheta_xi1) * (n_poly + 1))

    for j in 1:nz_g, i in 1:nr_g
        r    = grid.r[i]
        z    = grid.z[j]
        R    = sqrt(r^2 + z^2)
        xi   = R / alpha
        θ    = theta_at(xi)

        rho  = max(rho_c * θ^n_poly, T(1e-6) * rho_c)
        P    = P_central * θ^(n_poly + 1)
        P    = max(P, T(1e-10) * P_central)
        vphi = Omega * r

        U[:, i, j] .= ideal_prim_to_cons(rho, zero(T), zero(T), vphi, P; gamma=gamma)
    end
    return U
end

# ---------------------------------------------------------------------------
# 6. Smooth sine-wave advection (for convergence testing)
#
# Initial density: ρ(r,z) = ρ₀ + A sin(2π r / L_r) sin(2π z / L_z)
# Advected at constant velocity (v_r, v_z).
# Exact solution at time t: shift r → r - v_r t, z → z - v_z t.

"""
    smooth_advect_ic(grid; rho0=1.0, A=0.1, vr=0.5, vz=0.3, gamma=5/3) → U

Smooth 2D advection IC for 5th-order convergence testing.
"""
function smooth_advect_ic(grid::CylGrid{T};
                           rho0::T=one(T),
                           A::T=T(0.1),
                           vr::T=T(0.5),
                           vz::T=T(0.3),
                           gamma::T=grid.gamma) where {T}
    nr, nz = grid.nr, grid.nz
    nr_g, nz_g = nr + 2*NG, nz + 2*NG
    U = zeros(T, NQ, nr_g, nz_g)

    L_r = grid.nr * grid.dr
    L_z = grid.nz * grid.dz
    P0  = one(T)

    for j in 1:nz_g, i in 1:nr_g
        r   = grid.r[i]
        z   = grid.z[j]
        rho = rho0 + A * sin(T(2π) * r / L_r) * sin(T(2π) * z / L_z)
        U[:, i, j] .= ideal_prim_to_cons(rho, vr, vz, zero(T), P0; gamma=gamma)
    end
    return U
end

"""
    smooth_advect_exact(grid, t; rho0=1.0, A=0.1, vr=0.5, vz=0.3) → U_exact

Exact solution for smooth advection at time t (periodic domain).
"""
function smooth_advect_exact(grid::CylGrid{T}, t::T;
                              rho0::T=one(T),
                              A::T=T(0.1),
                              vr::T=T(0.5),
                              vz::T=T(0.3),
                              gamma::T=grid.gamma) where {T}
    nr, nz = grid.nr, grid.nz
    nr_g, nz_g = nr + 2*NG, nz + 2*NG
    U = zeros(T, NQ, nr_g, nz_g)

    L_r = grid.nr * grid.dr
    L_z = grid.nz * grid.dz
    P0  = one(T)

    for j in 1:nz_g, i in 1:nr_g
        r_shift = mod(grid.r[i] - vr * t, L_r)
        z_shift = mod(grid.z[j] - vz * t, L_z)
        # Adjust to domain [r_min, r_min + L_r]
        r_shift += grid.r_min
        z_shift += grid.z_min
        rho = rho0 + A * sin(T(2π) * r_shift / L_r) * sin(T(2π) * z_shift / L_z)
        U[:, i, j] .= ideal_prim_to_cons(rho, vr, vz, zero(T), P0; gamma=gamma)
    end
    return U
end
