# Initial conditions for Phase 1 test problems and Phase 3 PISN runs.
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

# ---------------------------------------------------------------------------
# 7. Analytic PISN progenitor IC (Phase 3)
#
# Non-rotating He-core model at the onset of the pair instability, based on
# an n=3 Lane-Emden polytrope (radiation-dominated: P ∝ ρ^{4/3}).
#
# Profile:
#   ρ(R) = ρ_c × θ(ξ)³,   ξ = R / α,  α = R_He / ξ₁(n=3)
#   T(R) = T_c × θ(ξ)       (radiation-dominated: T ∝ P^{1/4} ∝ ρ^{1/3} ∝ θ)
#   E    = ρe(ρ, T, ξ_O, ξ_Si)  [Stage 1 EOS]
#
# Composition:
#   R < R_O = R_O_frac × R_He → O-core: ξ_O = xi_O_core, ξ_Si = 0
#   R_O < R < R_He             → He-envelope: ξ_O = ξ_Si = 0
#
# Background (R > R_He): low-density, low-temperature placeholder.
#
# Density perturbation: δρ/ρ = delta_rho × sin(i×2.346) × cos(j×1.789)
# (deterministic, seeds RT instability; avoids Random stdlib dependency).
#
# Lane-Emden n=3 constants:
#   ξ₁ = 6.8968 (surface), θ'(ξ₁) = -0.04243
#   Central density: ρ_c = M_He / (4π α³ ξ₁² |θ'(ξ₁)|)

"""
    pisn_analytic_ic(grid; M_He=1.6e35, R_He=2e10, T_c=2e9,
                     xi_O_core=0.9, R_O_frac=0.5,
                     rho_bg=1e-3, T_bg=1e7, delta_rho=1e-3) → U

Analytic non-rotating PISN progenitor IC using an n=3 Lane-Emden density profile
(radiation-dominated polytrope) and the Stage 1 pair EOS.

- M_He     : He-core mass [g]                     (default ≈ 80 M☉)
- R_He     : He-core radius [cm]                  (default ≈ 2×10¹⁰ cm)
- T_c      : central temperature [K]              (default 2×10⁹ K, pair onset)
- xi_O_core: oxygen mass fraction in the O-core   (default 0.9)
- R_O_frac : O-core radius / R_He                 (default 0.5)
- rho_bg   : background density [g/cm³]           (default 10⁻³)
- T_bg     : background temperature [K]           (default 10⁷)
- delta_rho: relative density perturbation amplitude (default 10⁻³)

Requires grid.gamma ≤ 0 (Stage 1 EOS mode) for consistent thermodynamics.
The function uses Stage 1 EOS regardless of grid.gamma to set internal energy.
"""
# ---------------------------------------------------------------------------
# 8. 1D detonation in z-direction (Phase 2h)
#
# Sets up a planar detonation IC to test burning-hydro coupling.
# Left N_hot cells: hot burned ash (ξ_O=0, T=T_hot).
# Right cells: cold unburned oxygen fuel (ξ_O=1, T=T_fuel < T_floor → no pre-burning).
#
# The high pressure ratio (igniter vs fuel) launches a strong shock that heats the
# fuel above the activation temperature, triggering self-sustaining nuclear burning.
#
# CJ speed (strong detonation, γ_eff ≈ 5/3 at T_fuel):
#   D_CJ ≈ sqrt(2*(γ²-1)*q_O) ≈ 1.3×10⁹ cm/s for q_O=5×10¹⁷ erg/g, γ=5/3.
#
# Pair a lowered T_a_O (e.g. 2×10⁹ K) with BurningParams so the shock at
# T₂ ~ 7×10⁹ K exceeds the activation threshold.
#
# Reference: CLAUDE_PISN.md §5, Phase 2h.

"""
    detonation_z_ic(grid; rho_fuel=1e7, T_fuel=2e8, T_hot=4e10,
                    N_hot=25, xi_O_fuel=1.0) → U

1D detonation IC in the z-direction. Uses Stage 1 EOS (requires grid.gamma ≤ 0).

- Left N_hot interior cells (j ≤ NG+N_hot): hot burned ash (T=T_hot, ξ_O=0).
- Right cells: cold unburned oxygen fuel (T=T_fuel, ξ_O=xi_O_fuel).
- Both regions have density rho_fuel. v_r = v_z = v_φ = 0 everywhere.

For Phase 2h CJ speed verification, use a grid with large r_min (e.g. 1e11 cm)
so the cylindrical terms 1/r are negligible and the problem is effectively 1D in z.
Pair with BurningParams(T_a_O=2e9, T_floor=5e8) so that the shock temperature
T₂ ~ 7×10⁹ K triggers rapid burning while cold fuel (T=2e8 K) does not burn.
"""
function detonation_z_ic(grid::CylGrid{T};
                          rho_fuel::T  = T(1e7),
                          T_fuel::T    = T(2e8),
                          T_hot::T     = T(4e10),
                          N_hot::Int   = 25,
                          xi_O_fuel::T = one(T)) where {T}
    nr, nz = grid.nr, grid.nz
    nr_g, nz_g = nr + 2*NG, nz + 2*NG
    U = zeros(T, NQ, nr_g, nz_g)

    j_ignite = NG + N_hot   # last igniter column (in 1-indexed j)

    for j in 1:nz_g, i in 1:nr_g
        if j <= j_ignite
            # Hot burned ash: ξ_O = 0, ξ_Si = 0 (all Ni56 ash)
            rho   = rho_fuel
            T_c   = T_hot
            xi_O  = zero(T)
            xi_Si = zero(T)
        else
            # Cold unburned oxygen fuel
            rho   = rho_fuel
            T_c   = T_fuel
            xi_O  = xi_O_fuel
            xi_Si = zero(T)
        end

        rhoe = internal_energy_density(rho, T_c, xi_O, xi_Si)
        U[1, i, j] = rho
        U[5, i, j] = rhoe   # total energy = internal energy (KE = 0)
        U[6, i, j] = rho * xi_O
        U[7, i, j] = rho * xi_Si
    end
    return U
end

function pisn_analytic_ic(grid::CylGrid{T};
                           M_He::T      = T(1.6e35),
                           R_He::T      = T(2e10),
                           T_c::T       = T(2e9),
                           xi_O_core::T = T(0.9),
                           R_O_frac::T  = T(0.5),
                           rho_bg::T    = T(1e-3),
                           T_bg::T      = T(1e7),
                           delta_rho::T = T(1e-3)) where {T}

    # -------------------------------------------------------------------
    # 1. Solve Lane-Emden n=3 with RK4.
    #
    # System: dy₁/dξ = y₂,  dy₂/dξ = -y₁³ - (2/ξ) y₂
    # Initial conditions (Taylor series near ξ=0):
    #   θ(ε) ≈ 1 - ε²/6 + ε^4/40
    #   θ'(ε) ≈ -ε/3 + ε³/10

    xi1_n3     = T(6.8968)    # surface: θ(ξ₁) = 0 for n=3
    dtdxi_xi1  = T(-0.04243)  # θ'(ξ₁) for n=3

    n_pts = 4000
    xi_start = T(1e-3)
    h = (xi1_n3 * T(1.02) - xi_start) / (n_pts - 1)

    # Arrays for ξ and θ
    xi_table  = Vector{T}(undef, n_pts)
    th_table  = Vector{T}(undef, n_pts)

    # Taylor expansion at ξ_start
    xi_table[1]  = xi_start
    th_table[1]  = one(T) - xi_start^2/T(6) + xi_start^4/T(40)
    dth          = -xi_start/T(3) + xi_start^3/T(10)

    for k in 2:n_pts
        xi  = xi_table[k-1]
        th  = th_table[k-1]
        th_pos = max(th, zero(T))

        # RK4 for (theta, dtheta/dxi)
        # f2(xi, th, dth) = -th^3 - (2/xi) * dth  (n=3)
        k1_th  = dth
        k1_dth = -th_pos^3 - T(2)/xi * dth

        xi2  = xi + h/T(2);  th2  = th + h/T(2)*k1_th;  dth2 = dth + h/T(2)*k1_dth
        th2p = max(th2, zero(T))
        k2_th  = dth2
        k2_dth = -th2p^3 - T(2)/xi2 * dth2

        xi3  = xi + h/T(2);  th3  = th + h/T(2)*k2_th;  dth3 = dth + h/T(2)*k2_dth
        th3p = max(th3, zero(T))
        k3_th  = dth3
        k3_dth = -th3p^3 - T(2)/xi3 * dth3

        xi4  = xi + h;  th4  = th + h*k3_th;  dth4 = dth + h*k3_dth
        th4p = max(th4, zero(T))
        k4_th  = dth4
        k4_dth = -th4p^3 - T(2)/xi4 * dth4

        xi_table[k] = xi + h
        th_new      = th + h/T(6)*(k1_th + T(2)*k2_th + T(2)*k3_th + k4_th)
        th_table[k] = max(th_new, zero(T))
        dth         = dth + h/T(6)*(k1_dth + T(2)*k2_dth + T(2)*k3_dth + k4_dth)
    end

    # Interpolation helper
    function theta_at(xi::T)
        xi <= xi_start && return th_table[1]
        xi >= xi_table[end] && return zero(T)
        idx = searchsortedfirst(xi_table, xi)
        idx = clamp(idx, 2, n_pts)
        frac = (xi - xi_table[idx-1]) / (xi_table[idx] - xi_table[idx-1])
        return th_table[idx-1] * (one(T)-frac) + th_table[idx] * frac
    end

    # -------------------------------------------------------------------
    # 2. Physical scale factors.
    #
    # ρ_c from mass formula: M = 4π ρ_c α³ × (-ξ₁² θ'(ξ₁))
    alpha = R_He / xi1_n3
    rho_c = M_He / (T(4π) * alpha^3 * xi1_n3^2 * abs(dtdxi_xi1))

    # Oxygen-core radius
    R_O = R_O_frac * R_He

    # -------------------------------------------------------------------
    # 3. Fill the grid.

    nr, nz = grid.nr, grid.nz
    nr_g, nz_g = nr + 2*NG, nz + 2*NG
    U = zeros(T, NQ, nr_g, nz_g)

    for j in 1:nz_g, i in 1:nr_g
        r = grid.r[i]
        z = grid.z[j]
        R = sqrt(r^2 + z^2)
        ξ = R / alpha

        # Deterministic perturbation (seeds RT instability)
        perturb = one(T) + delta_rho * sin(T(i) * T(2.346)) * cos(T(j) * T(1.789))

        if ξ < xi1_n3
            # Inside the star
            θ      = theta_at(ξ)
            rho    = rho_c * θ^3 * perturb
            T_cell = T_c * θ               # radiation-dominated T ∝ θ

            # Composition
            xi_O  = R < R_O ? xi_O_core : zero(T)
            xi_Si = zero(T)
        else
            # Background (He envelope / vacuum)
            rho    = rho_bg
            T_cell = T_bg
            xi_O   = zero(T)
            xi_Si  = zero(T)
        end

        # Internal energy from Stage 1 EOS
        rhoe = internal_energy_density(rho, T_cell, xi_O, xi_Si)
        E    = rhoe   # v_r = v_z = v_φ = 0 (non-rotating, stationary)

        U[1, i, j] = rho
        U[5, i, j] = E
        U[6, i, j] = rho * xi_O
        U[7, i, j] = rho * xi_Si
    end
    return U
end
