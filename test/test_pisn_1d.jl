# test_pisn_1d.jl — Phase 2i: Analytic PISN Progenitor IC Validation
#
# Verifies that the analytic PISN IC (Lane-Emden n=3 polytrope + Stage 1 EOS +
# monopole/multipole gravity) initialises correctly and survives a short
# gravity-coupled evolution without numerical failure.
#
# Note: At T_c=1e10 K the Stage 1 EOS has significant pair pressure (~70%),
# so the true hydrostatic structure differs from the Lane-Emden n=3 polytrope.
# Full equilibrium requires the Helmholtz EOS (Phase 3).  Here we test that:
#   (a) the IC is initialized correctly (density, temperature, composition),
#   (b) self-gravity is computed (φ_center < 0), and
#   (c) the star survives a short t_end=0.05 s evolution without NaN/collapse.
# t_end = 0.05 s << t_dyn ≈ 7.6 s: one dynamical-time check is deferred to Phase 3.
#
# Tests (CLAUDE_PISN.md §5, Phase 2i partial validation):
#   1. Initial state: T_center in [0.5 T_c, T_c]; mass > 0.3 M_He;
#      γ_eff < 4/3+0.05 at center (pair/radiation dominated — near-critical regime).
#   2. Short evolution stability: after evolving 0.05 s under gravity (no burning),
#      ρ_max stays within factor 5 of initial ρ_max and is finite.
#   3. Mass conservation: mass conserved to within 5% over the short run.
#   4. No burning: total Ni56 mass ≈ 0 (bp=nothing).
#
# Grid: nr=nz=16, dr=dz=5e9 cm, r_min=0 (quadrant: r≥0, z≥0).
# Boundary: axis at r=0 (BC_AXIS), equatorial reflect at z=0 (BC_REFLECT_Z).
# M_He ≈ 80 M_sun (1.6e35 g), R_He = 2e10 cm, T_c = 1e10 K.

@testset "Phase 2i: PISN progenitor stability" begin

    # -------------------------------------------------------------------
    # Grid: first quadrant (r≥0, z≥0) with 16×16 cells
    nr   = 16
    nz   = 16
    dr   = Float64(5e9)   # cm — R_He=2e10 cm → ~4 cells per R_He
    dz   = Float64(5e9)
    r_min = Float64(0.0)
    z_min = Float64(0.0)

    grid = CylGrid(nr, nz, dr, dz;
                   r_min=r_min, z_min=z_min,
                   gamma=Float64(-1))   # Stage 1 EOS

    # PISN parameters: 80 M_sun He core at pair-instability onset
    M_He  = Float64(1.6e35)   # g  (~80 M_sun)
    R_He  = Float64(2e10)     # cm
    T_c   = Float64(1e10)     # K  — radiation-dominated → n=3 self-consistent
    # At T=1e10 K: P_rad ~ 5 P_gas → radiation dominates → γ_eff ≈ 4/3

    U = pisn_analytic_ic(grid;
                          M_He=M_He, R_He=R_He, T_c=T_c,
                          xi_O_core=Float64(0.9),
                          R_O_frac=Float64(0.5),
                          rho_bg=Float64(1e-3),
                          T_bg=Float64(1e7),
                          delta_rho=Float64(0.0))  # no perturbations for stability test

    ir, iz = interior_range(grid)

    # -------------------------------------------------------------------
    @testset "Initial state consistency" begin
        W0 = allocate_primitives(U)
        update_primitives!(W0, U, grid)

        # Temperature in the first interior cell (at r=dr/2, z=dz/2, so ξ≈1.2)
        # is T_c × θ(ξ), which is below T_c; accept 0.5 T_c < T_center < T_c.
        T_center = W0[9, NG+1, NG+1]
        @test T_center > 0.5 * T_c   # well inside stellar interior
        @test T_center < T_c          # first cell is not at ξ=0

        # γ_eff at center: should be near 4/3 (pair+radiation dominated)
        rho_c  = W0[1, NG+1, NG+1]
        xi_O_c = W0[6, NG+1, NG+1]
        xi_S_c = W0[7, NG+1, NG+1]
        geff_c = gamma_eff(rho_c, T_c, xi_O_c, xi_S_c)
        @test geff_c < 4.0/3.0 + 0.05   # near-critical (pair+radiation regime)
        @printf("  γ_eff at center = %.4f (limit 4/3 = %.4f)\n", geff_c, 4.0/3.0)

        # Total mass in domain: 2π ∫ ρ r dr dz (quadrant, multiply by 4 for full sphere)
        M_domain = Float64(0.0)
        for (ii, i) in enumerate(ir)
            r_i = grid.r[i]
            for (jj, j) in enumerate(iz)
                dV = 2*π * r_i * dr * dz
                M_domain += U[1, i, j] * dV
            end
        end
        # × 2 for full z-axis (upper+lower hemisphere), × 1 for azimuthal (2π already in)
        M_total = 2.0 * M_domain
        @printf("  Mass in domain: %.3e g  (M_He = %.3e g)\n", M_total, M_He)
        @test M_total > 0.3 * M_He   # at least 30% of stellar mass on grid

        # All densities positive
        @test all(U[1, ir, iz] .> 0)
        @test all(U[5, ir, iz] .> 0)
    end

    # -------------------------------------------------------------------
    # Self-gravity
    grav = GravityState(grid)
    update_gravity!(grav, U, grid)

    @testset "Gravity initialized" begin
        # Central potential should be negative (bound system)
        phi_center = grav.phi[NG+1, NG+1]
        @test phi_center < 0.0
        @printf("  φ_center = %.3e erg/g\n", phi_center)

        # Gradient magnitudes should be positive in outer cells
        @test any(abs.(grav.gr) .> 0)
        @test any(abs.(grav.gz) .> 0)
    end

    # -------------------------------------------------------------------
    # Reference quantities for conservation checks
    M_ref = Float64(0.0)
    for (ii, i) in enumerate(ir), (jj, j) in enumerate(iz)
        r_i = grid.r[i]
        M_ref += U[1, i, j] * 2*π * r_i * dr * dz
    end
    rho_max_0 = maximum(U[1, ir, iz])
    # Initial M_Ni (IC has xi_O=0 in outer shell, so M_Ni_0 > 0 from the start)
    M_Ni_0 = burning_diagnostics(U, grid).M_Ni

    # -------------------------------------------------------------------
    # Evolve for 0.05 s under gravity, no burning
    # (t_dyn = 1/sqrt(G ρ_c) ≈ 7.6 s for ρ_c ~ 1.3e5 g/cm³)
    bc = BoundarySpec(BC_AXIS, BC_OUTFLOW, BC_REFLECT_Z, BC_OUTFLOW)

    U_run = copy(U)
    t_end = Float64(0.05)   # << t_dyn ≈ 7.6 s; just checks the gravity+hydro coupling
    evolve!(U_run, grid, bc, t_end;
            cfl=Float64(0.5), gamma=Float64(-1),
            bp=nothing,                     # no burning
            grav=grav,
            rho_floor=Float64(1e-20),
            P_floor=Float64(1e-30))

    # -------------------------------------------------------------------
    @testset "Short-evolution stability: no NaN or large excursion" begin
        rho_max_f = maximum(U_run[1, ir, iz])
        @printf("  ρ_max: initial=%.3e, final=%.3e, ratio=%.2f\n",
                rho_max_0, rho_max_f, rho_max_f/rho_max_0)
        # Density must be finite and not wildly different in 0.05 s << t_dyn
        @test isfinite(rho_max_f)
        @test rho_max_f / rho_max_0 < 5.0
        @test rho_max_f / rho_max_0 > 0.2
    end

    @testset "Mass conservation" begin
        M_final = Float64(0.0)
        for (ii, i) in enumerate(ir), (jj, j) in enumerate(iz)
            r_i = grid.r[i]
            M_final += U_run[1, i, j] * 2*π * r_i * dr * dz
        end
        mass_err = abs(M_final - M_ref) / M_ref
        @printf("  Mass conservation: M_ref=%.3e, M_final=%.3e, err=%.4f\n",
                M_ref, M_final, mass_err)
        @test mass_err < 0.05   # < 5% mass loss (outflow BC allows some escape)
    end

    @testset "No burning without bp" begin
        # With bp=nothing, no burning reactions occur → M_Ni should not increase
        # (M_Ni_0 > 0 already from the IC outer shell where xi_O=0)
        diag = burning_diagnostics(U_run, grid)
        delta_M_Ni = diag.M_Ni - M_Ni_0
        @printf("  M_Ni56 change (no burning): delta = %.3e g (%.3e of M_He)\n",
                delta_M_Ni, delta_M_Ni / M_He)
        @test delta_M_Ni < 0.01 * M_He   # no significant burning (<1% of star)
    end

end
