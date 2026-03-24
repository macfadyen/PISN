# Tests for nuclear burning module (Phase 2).
#
# Tests:
#   1. burn_cell returns unchanged state below T_floor.
#   2. Oxygen-only burning: ξ_O decreases exponentially, ξ_Si increases.
#   3. Energy is always non-decreasing (burning releases energy).
#   4. Ni56 mass fraction X_Ni = 1 - ξ_O - ξ_Si is non-negative.
#   5. Full detonation: all oxygen consumed for large dt at high T.
#   6. Energy conservation: ΔE = ρ(q_O |Δξ_O| + q_Si |Δξ_Si|).
#   7. Silicon-only burning: analogous to oxygen test.

@testset "Nuclear burning" begin

    bp = BurningParams()  # default parameters

    # -------------------------------------------------------------------------
    @testset "No burning below T_floor" begin
        rho  = 1e6           # g/cm³
        xi_O = 0.8
        xi_Si = 0.1
        E    = 1e18          # erg/cm³
        dt   = 1.0           # s (large)
        T_cold = bp.T_floor * 0.5

        xi_O2, xi_Si2, E2 = burn_cell(rho, xi_O, xi_Si, E, T_cold, dt, bp)
        @test xi_O2  ≈ xi_O
        @test xi_Si2 ≈ xi_Si
        @test E2     ≈ E
    end

    # -------------------------------------------------------------------------
    @testset "Oxygen burns: ξ_O decreases, ξ_Si increases" begin
        rho   = 1e7
        xi_O  = 0.9
        xi_Si = 0.0
        E     = 1e20
        # At T ≈ T_a_O / log(10): τ_O ≈ 10 × τ_O0, so burn ≈ 1-exp(-dt/τ_O)
        T_hot = bp.T_a_O / log(Float64(1e3))   # τ_O = τ_O0 * 1000; burn ~O(1) for dt~tau_O0
        dt    = bp.tau_O0 * 1000.0             # dt >> τ_O0 but comparable to τ_O

        xi_O2, xi_Si2, E2 = burn_cell(rho, xi_O, xi_Si, E, T_hot, dt, bp)
        @test xi_O2  < xi_O    # oxygen depleted
        @test xi_Si2 > xi_Si   # silicon produced
        @test E2     > E       # energy released
        @test xi_O2  ≥ 0.0     # non-negative
        @test xi_Si2 ≥ 0.0
    end

    # -------------------------------------------------------------------------
    @testset "Energy conservation identity" begin
        rho   = 1e7
        xi_O  = 0.8
        xi_Si = 0.1
        E     = 1e20
        T_hot = bp.T_a_O / log(Float64(100))
        dt    = bp.tau_O0 * 100.0

        xi_O2, xi_Si2, E2 = burn_cell(rho, xi_O, xi_Si, E, T_hot, dt, bp)

        Δxi_O  = xi_O2  - xi_O
        Δxi_Si = xi_Si2 - xi_Si
        ΔE_expected = rho * (bp.q_O * (-Δxi_O) + bp.q_Si * (-Δxi_Si))
        ΔE_actual   = E2 - E

        @test ΔE_actual ≈ ΔE_expected rtol=1e-10
    end

    # -------------------------------------------------------------------------
    @testset "Full detonation: all O consumed at extreme T, large dt" begin
        rho   = 1e7
        xi_O  = 1.0
        xi_Si = 0.0
        E     = 1e20
        T_extreme = 1e11    # well above T_a_O = 2.4e10 → τ_O ≈ τ_O0 * exp(0.24) ≈ τ_O0 * 1.27
        dt    = bp.tau_O0 * 1000.0   # >> τ_O

        xi_O2, xi_Si2, E2 = burn_cell(rho, xi_O, xi_Si, E, T_extreme, dt, bp)

        @test xi_O2  < 1e-10   # essentially all oxygen gone
        @test E2     > E
    end

    # -------------------------------------------------------------------------
    @testset "Ni56 non-negative: X_Ni = 1 - ξ_O - ξ_Si ≥ 0" begin
        rho   = 1e8
        xi_O  = 0.5
        xi_Si = 0.3
        E     = 1e21
        T_hot = 5e10
        dt    = 1.0

        xi_O2, xi_Si2, E2 = burn_cell(rho, xi_O, xi_Si, E, T_hot, dt, bp)
        X_Ni = 1.0 - xi_O2 - xi_Si2

        @test X_Ni ≥ -1e-12   # allow tiny floating-point negatives
        @test xi_O2  ≥ 0.0
        @test xi_Si2 ≥ 0.0
        @test xi_O2  ≤ 1.0
        @test xi_Si2 ≤ 1.0
    end

    # -------------------------------------------------------------------------
    @testset "Silicon-only burning: ξ_Si decreases when O is exhausted" begin
        rho   = 1e7
        xi_O  = 0.0
        xi_Si = 0.9
        E     = 1e20
        # Need T >> T_a_Si = 4e10 for significant Si burning
        T_hot = bp.T_a_Si / log(Float64(1e2))   # τ_Si ≈ 100 × τ_Si0
        dt    = bp.tau_Si0 * 100.0

        xi_O2, xi_Si2, E2 = burn_cell(rho, xi_O, xi_Si, E, T_hot, dt, bp)
        @test xi_O2  ≈ 0.0    # no oxygen to burn
        @test xi_Si2 < xi_Si  # silicon depleted
        @test E2     > E      # energy from Si burning
    end

    # -------------------------------------------------------------------------
    @testset "burn_step! on a small grid (CPU)" begin
        # 4×4 interior grid, uniform hot state
        grid = CylGrid(4, 4, Float64(1e8), Float64(1e8);
                       r_min=Float64(1e8), gamma=Float64(5)/Float64(3))
        nr_g = grid.nr + 2*NG
        nz_g = grid.nz + 2*NG
        U = zeros(Float64, NQ, nr_g, nz_g)

        # Fill with a hot, O-rich state
        rho0  = 1e7
        xi_O0 = 0.8
        T0    = 5e10   # hot enough to burn O
        # Use ideal gas to set E
        mu    = mean_mol_weight(Float64(xi_O0), Float64(0.0))
        P0    = rho0 * KB * T0 / (mu * MP)
        gamma = grid.gamma
        E0    = P0 / (gamma - 1)

        for j in 1:nz_g, i in 1:nr_g
            U[1, i, j] = rho0
            U[5, i, j] = E0
            U[6, i, j] = rho0 * xi_O0
        end

        # Build primitive array and burn
        W = allocate_primitives(U)
        update_primitives!(W, U, grid)
        bp_test = BurningParams()

        xi_O_before = U[6, NG+1, NG+1] / U[1, NG+1, NG+1]
        burn_step!(U, W, grid, Float64(1e-2), bp_test)
        xi_O_after = U[6, NG+1, NG+1] / U[1, NG+1, NG+1]

        @test xi_O_after < xi_O_before     # burning occurred
        @test xi_O_after ≥ 0.0             # non-negative
    end

    # -------------------------------------------------------------------------
    @testset "burning_diagnostics: mass conservation" begin
        grid = CylGrid(8, 8, Float64(1e8), Float64(1e8);
                       r_min=Float64(1e8), gamma=Float64(5)/Float64(3))
        nr_g = grid.nr + 2*NG
        nz_g = grid.nz + 2*NG
        U = zeros(Float64, NQ, nr_g, nz_g)

        rho0   = 1e7
        xi_O0  = 0.6
        xi_Si0 = 0.3
        mu     = mean_mol_weight(Float64(xi_O0), Float64(xi_Si0))
        P0     = rho0 * KB * 1e9 / (mu * MP)
        E0     = P0 / (grid.gamma - 1)

        for j in 1:nz_g, i in 1:nr_g
            U[1, i, j] = rho0
            U[5, i, j] = E0
            U[6, i, j] = rho0 * xi_O0
            U[7, i, j] = rho0 * xi_Si0
        end

        diag = burning_diagnostics(U, grid)

        # Total mass: M_O + M_Si + M_Ni = M_total (not directly checked, but non-negative)
        @test diag.M_O   > 0
        @test diag.M_Si  > 0
        @test diag.M_Ni  ≥ 0
        # Check that X_Ni = 1 - xi_O0 - xi_Si0 = 0.1 fraction of total baryonic mass
        # (M_Ni / (M_O + M_Si + M_Ni) ≈ 0.1)
        M_total = diag.M_O + diag.M_Si + diag.M_Ni
        @test abs(diag.M_O / M_total  - xi_O0)  < 1e-6
        @test abs(diag.M_Si / M_total - xi_Si0) < 1e-6
    end
end
