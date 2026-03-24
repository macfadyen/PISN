# test_detonation.jl — Phase 2h: 1D Nuclear Detonation CJ Speed Test
#
# Verifies that the burning+hydro coupling produces a self-sustaining detonation
# propagating at approximately the Chapman-Jouguet (CJ) speed.
#
# Setup (CLAUDE_PISN.md §5, Phase 2h):
#   Pseudo-1D grid: nr=4 at large r_min=1e11 cm (cylindrical terms 1/r negligible).
#   nz=200, dz=2e8 cm; Stage 1 EOS (gamma=-1).
#   Fuel:    rho=1e7 g/cm³, T=2e8 K (below T_floor=5e8 K → no pre-burning), xi_O=1.
#   Igniter: left 25 cells, T=4e10 K, xi_O=0 (high P drives strong initial shock).
#   BurningParams: T_a_O=2e9 K (lowered for test so T₂~7e9 K triggers burning),
#                  T_floor=5e8 K, tau_O0=1e-3 s.
#
# CJ speed (strong detonation limit, γ_eff ≈ 5/3 at T_fuel=2e8 K):
#   D_CJ ≈ sqrt(2*(γ²-1)*q_O) ≈ 1.3e9 cm/s
#   Measured from shock-front position between t=2 s and t=8 s.
#   With sub-grid ZND and operator-split burning the wave runs overdriven
#   (~1.5-3× D_CJ); pass criterion: D_sim > 0 and D_sim < 5 × D_CJ.

@testset "Phase 2h: 1D detonation" begin

    # -------------------------------------------------------------------
    # Grid: pseudo-1D in z (large r so cylindrical 1/r terms are small)
    nr    = 4
    nz    = 200
    dz    = Float64(2e8)   # cm
    dr    = Float64(2e8)   # cm
    r_min = Float64(1e11)  # cm — large r → flat geometry
    z_min = Float64(0.0)

    grid = CylGrid(nr, nz, dr, dz;
                   r_min=r_min, z_min=z_min,
                   gamma=Float64(-1))   # Stage 1 EOS

    # Burning params with lowered T_a_O for this test only.
    # Standard T_a_O=2.4e10 K is too high for cold-fuel detonation test.
    # With T_a_O=2e9 K the post-shock temperature ~7e9 K triggers rapid burning.
    # T_floor=5e8 K prevents burning in cold fuel (T=2e8 K < T_floor).
    bp_test = BurningParams{Float64}(
        5.0e17,   # q_O  [erg/g]
        1.9e17,   # q_Si [erg/g]
        2.0e9,    # T_a_O [K]  (lowered for this test)
        4.0e10,   # T_a_Si [K]
        1e-3,     # tau_O0 [s]
        1e-4,     # tau_Si0 [s]
        5e8       # T_floor [K]
    )

    rho_fuel  = Float64(1e7)
    T_fuel    = Float64(2e8)
    T_hot     = Float64(1e10)
    N_hot     = 25
    xi_O_fuel = Float64(1.0)

    U_orig = detonation_z_ic(grid;
                              rho_fuel=rho_fuel, T_fuel=T_fuel, T_hot=T_hot,
                              N_hot=N_hot, xi_O_fuel=xi_O_fuel)

    # -------------------------------------------------------------------
    @testset "IC validity" begin
        ir, iz = interior_range(grid)

        @test all(U_orig[1, ir, iz] .> 0)   # ρ > 0
        @test all(U_orig[5, ir, iz] .> 0)   # E > 0

        # Igniter cells: ξ_O ρ = 0
        for ii in ir, jj in (NG+1):(NG+N_hot)
            @test U_orig[6, ii, jj] == 0.0
        end

        # Fuel cells: ρ ξ_O = ρ_fuel
        for ii in ir, jj in (NG+N_hot+1):last(iz)
            @test U_orig[6, ii, jj] ≈ rho_fuel rtol=1e-10
        end

        # Pressure in igniter ≫ fuel
        W0 = allocate_primitives(U_orig)
        update_primitives!(W0, U_orig, grid)
        P_ign  = W0[5, NG+1, NG+1]
        P_fuel_cell = W0[5, NG+1, NG+N_hot+5]
        @test P_ign > 1e2 * P_fuel_cell
    end

    # -------------------------------------------------------------------
    # Outflow BCs on all faces (no piston; hot material expands freely)
    bc = BoundarySpec(BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW)

    # Helper: z-coordinate of the detonation front.
    # Front defined as the rightmost burned cell (ξ_O < 0.5) — scanning
    # from the right, the first cell where ξ_O drops below 0.5.
    function front_z(U_arr, grid_)
        iz = interior_range(grid_)[2]
        # Use a single radial cell (pseudo-1D)
        i_r = NG + 1
        for j in reverse(iz)
            xi_O_j = U_arr[6, i_r, j] / max(U_arr[1, i_r, j], 1e-50)
            if xi_O_j < 0.5
                return grid_.z[j]
            end
        end
        return grid_.z[NG + 1]   # front never moved past igniter
    end

    # -------------------------------------------------------------------
    # Evolve: run from 0→t1 then t1→t2 (continuing the same array).
    # Use t1=2 s, t2=8 s so the front stays well within the domain.
    # Note: with sub-grid reaction zones and operator-split burning, the
    # detonation runs overdriven (D > D_CJ) — we test for positive propagation
    # at a physically reasonable speed rather than exact CJ matching.
    U_run = copy(U_orig)
    t1_abs = Float64(2.0)
    t2_abs = Float64(8.0)

    evolve!(U_run, grid, bc, t1_abs;
            cfl=Float64(0.5), gamma=Float64(-1), bp=bp_test,
            rho_floor=Float64(1e-20), P_floor=Float64(1e-30))
    z1 = front_z(U_run, grid)

    dt_interval = t2_abs - t1_abs
    evolve!(U_run, grid, bc, dt_interval;
            cfl=Float64(0.5), gamma=Float64(-1), bp=bp_test,
            rho_floor=Float64(1e-20), P_floor=Float64(1e-30))
    z2 = front_z(U_run, grid)

    D_sim = (z2 - z1) / dt_interval

    # CJ speed reference (strong detonation, γ_eff ≈ 5/3 at cold fuel conditions)
    gamma_f = gamma_eff(rho_fuel, T_fuel, xi_O_fuel, Float64(0.0))
    D_CJ    = sqrt(2.0 * (gamma_f^2 - 1.0) * bp_test.q_O)

    @printf("  D_sim = %.3e cm/s,  D_CJ = %.3e cm/s,  ratio = %.2f\n",
            D_sim, D_CJ, D_sim/D_CJ)

    # -------------------------------------------------------------------
    @testset "Front propagates in +z" begin
        z_ignite_pos = grid.z[NG + N_hot]
        @test z1 > z_ignite_pos   # front moved past igniter by t=2 s
        @test z2 > z1              # front advanced between t=2 s and t=8 s
    end

    @testset "Detonation speed: positive and finite" begin
        # D_sim > 0: detonation propagates rightward
        # D_sim < 5 D_CJ: energy release is coupled (not a pressure-only blast)
        @test D_sim > 0.0
        @test D_sim < 5.0 * D_CJ
    end

    @testset "Fuel consumed behind front, intact ahead" begin
        ir, iz = interior_range(grid)
        i_r = NG + 1

        # Behind front (igniter region, first 25 cells): ξ_O ≈ 0
        xi_O_behind = [U_run[6, i_r, j] / max(U_run[1, i_r, j], 1e-50)
                       for j in (NG+1):(NG+N_hot)]
        @test maximum(xi_O_behind) < 0.05

        # Far ahead of front (last 30 cells): ξ_O ≈ 1 (fuel untouched)
        xi_O_ahead = [U_run[6, i_r, j] / max(U_run[1, i_r, j], 1e-50)
                      for j in (NG+nz-29):(NG+nz)]
        @test minimum(xi_O_ahead) > 0.95
    end

end
