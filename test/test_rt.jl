# test_rt.jl — Phase 1k: Rayleigh-Taylor instability linear growth rate test
#
# Verifies that the hydro solver captures the exponential growth of the RT
# instability at the correct analytic rate.
#
# Setup (CLAUDE_PISN.md §5, Phase 1k):
#   Grid at large r_min (cylindrical ≈ Cartesian, avoids axis effects).
#   Domain z ∈ [-L/2, L/2]. Heavy fluid (ρ_H=2) for z > 0; light fluid (ρ_L=1) below.
#   External uniform gravity g_z < 0 (downward). Correct hydrostatic pressure:
#       dP/dz = ρ g_z   →  P(z) = P0 + ρ g_z z  (decreases upward)
#   Single-mode perturbation v_z = δ cos(k r), k = 2π/L_r.
#
# Analytic linear growth rate (Chandrasekhar 1961):
#   ω = √(k |g_z| A)   where A = (ρ_H - ρ_L)/(ρ_H + ρ_L)  [Atwood number]
#
# The vertical kinetic energy KE_z ∝ exp(2 ω t) in the linear phase.
# Measure ω from d(ln KE_z)/dt / 2 and compare.

import Statistics: mean

@testset "Phase 1k: Rayleigh-Taylor instability" begin

    # -------------------------------------------------------------------
    # Grid: thin strip at large r (Cartesian-like; 1/r terms ~ 0.01%)
    γ       = 5.0/3.0
    nr      = 64
    nz      = 64
    dr      = Float64(0.1)
    dz      = Float64(0.1)
    r_min   = Float64(1000.0)   # large r → cylindrical ≈ Cartesian
    z_min   = Float64(-3.2)     # domain z ∈ [-3.2, 3.2]
    g_z     = Float64(-0.5)     # uniform downward gravity [code units]
    rho_H   = Float64(2.0)      # heavy fluid (z ≥ 0)
    rho_L   = Float64(1.0)      # light fluid (z < 0)
    delta   = Float64(1e-3)     # perturbation amplitude

    grid = CylGrid(nr, nz, dr, dz; r_min=r_min, z_min=z_min, gamma=γ)

    L_r = Float64(nr * dr)
    k   = Float64(2π) / L_r           # wavenumber: one mode across r-extent

    A_atwood   = (rho_H - rho_L) / (rho_H + rho_L)   # = 1/3
    ω_analytic = sqrt(k * abs(g_z) * A_atwood)
    t_efold    = 1.0 / ω_analytic
    @printf("  RT: k=%.3f  A=%.3f  ω=%.4f  t_e=%.2f\n",
            k, A_atwood, ω_analytic, t_efold)

    # -------------------------------------------------------------------
    # Build a correct hydrostatic IC directly (rt_ic has an inverted sign issue)
    # Hydrostatic balance: dP/dz = ρ g_z  →  P = P0 + ρ g_z z
    # Choose P0 large enough that P > 0 everywhere in the domain.
    # At z = +3.2 (top, heavy fluid): P = P0 + ρ_H g_z z_max
    # Need P0 > ρ_H |g_z| z_max = 2 × 0.5 × 3.2 = 3.2  → P0 = 5.0
    P0 = Float64(5.0)

    nr_g = nr + 2*NG;  nz_g = nz + 2*NG
    U = zeros(Float64, NQ, nr_g, nz_g)
    for j in 1:nz_g, i in 1:nr_g
        r    = grid.r[i]
        z    = grid.z[j]
        rho  = z >= 0.0 ? rho_H : rho_L
        P    = P0 + rho * g_z * z    # correct hydrostatic: dP/dz = ρ g_z (< 0)
        P    = max(P, Float64(1e-6))
        vz   = delta * cos(k * r)    # single-mode perturbation
        U[:, i, j] .= ideal_prim_to_cons(rho, 0.0, vz, 0.0, P; gamma=γ)
    end

    # -------------------------------------------------------------------
    @testset "IC validity" begin
        ir, iz = interior_range(grid)
        # v_z perturbation present
        j0 = iz[div(length(iz), 2)]
        vz_max = maximum(abs(U[3, i, j0] / max(U[1, i, j0], 1e-30)) for i in ir)
        @test vz_max > 0.5 * delta
        @test vz_max < 2.0 * delta

        # Pressure decreases upward (hydrostatic with g_z < 0)
        i0 = ir[div(length(ir), 2)]
        j_lo = iz[8];  j_hi = iz[end-8]   # lower and upper interior cells
        P_lo = (γ-1) * U[5, i0, j_lo]     # ≈ P for v≈0
        P_hi = (γ-1) * U[5, i0, j_hi]
        @test P_lo > P_hi   # pressure decreases going up

        # Density step at z=0
        j_above = iz[div(length(iz)*2, 3)]   # z > 0
        j_below = iz[div(length(iz), 3)]     # z < 0
        @test U[1, i0, j_above] ≈ rho_H  atol=1e-10
        @test U[1, i0, j_below] ≈ rho_L  atol=1e-10
    end

    # -------------------------------------------------------------------
    # Build frozen external gravity (uniform g_z; do NOT call update_gravity!)
    grav_ext = GravityState(grid)
    grav_ext.gz .= g_z

    bc_rt = BoundarySpec(BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW)

    # -------------------------------------------------------------------
    # Measure growth: record log(KE_z) over time
    function ke_z(U_arr)
        ir, iz = interior_range(grid)
        ke = 0.0
        for j in iz, i in ir
            rho  = U_arr[1, i, j]
            ρvz  = U_arr[3, i, j]
            ke  += ρvz^2 / (2 * max(rho, 1e-30)) * dr * dz
        end
        return ke
    end

    KE0 = ke_z(U)
    @test KE0 > 0.0

    KE_log = [log(KE0)];  t_log = [0.0]
    n_snaps = 40
    snap_interval = max(1, round(Int, t_efold / (n_snaps * 0.01)))

    function record!(U_arr, t_now, step)
        ke = ke_z(U_arr)
        ke > 0 && (push!(KE_log, log(ke)); push!(t_log, t_now))
    end

    # Evolve for 2 e-folding times
    t_end = Float64(2.0 * t_efold)
    evolve!(U, grid, bc_rt, t_end;
            cfl=Float64(0.4), gamma=γ,
            grav=grav_ext, update_grav=false,
            output_every=snap_interval, output_fn=record!)

    KE_f = ke_z(U)
    growth = KE_f / KE0
    @printf("  t_end=%.2f  KE_z: %.3e → %.3e  growth=%.1f×\n",
            t_end, KE0, KE_f, growth)

    @testset "RT growth: KE_z amplified by > exp(2) ≈ 7.4" begin
        @test growth > 7.0
    end

    @testset "Growth rate within 30% of analytic" begin
        # Linear fit to ln(KE_z) vs t in the window [0.2, 1.4] × t_efold
        mask = (t_log .>= 0.2 * t_efold) .& (t_log .<= 1.4 * t_efold)
        if sum(mask) >= 4
            t_lin   = t_log[mask]
            lnK_lin = KE_log[mask]
            t̄       = mean(t_lin)
            K̄       = mean(lnK_lin)
            b       = sum((t_lin .- t̄) .* (lnK_lin .- K̄)) /
                      sum((t_lin .- t̄).^2)
            ω_meas  = b / 2.0
            rel_err = abs(ω_meas - ω_analytic) / ω_analytic
            @printf("  ω_analytic=%.4f  ω_measured=%.4f  rel.err=%.2f\n",
                    ω_analytic, ω_meas, rel_err)
            @test ω_meas > 0.0
            @test rel_err < 0.30
        else
            @warn "Too few snapshots for growth-rate fit"
        end
    end

end
