# Tests for the primitive variable module (Phase 2).
#
# Tests:
#   1. cons_to_prim_scalar round-trips: ideal gas conserved → prim → compare.
#   2. Stage 1 EOS path: gamma ≤ 0 triggers EOS solver.
#   3. update_primitives! fills W correctly for ideal gas.
#   4. W[8]=cs > 0 everywhere for non-trivial states.
#   5. W[9]=T > 0 for ideal gas proxy temperature.

@testset "Primitive variables" begin

    gamma_ig = Float64(5)/Float64(3)

    # -------------------------------------------------------------------------
    @testset "cons_to_prim_scalar ideal gas round-trip" begin
        # Set up a state with known primitives, convert to conserved, then back.
        rho   = Float64(2.0)
        vr    = Float64(1e5)
        vz    = Float64(-3e4)
        vphi  = Float64(5e4)
        P     = Float64(1e14)
        xi_O  = Float64(0.7)
        xi_Si = Float64(0.2)

        # Conserved (ideal gas)
        rhoe = P / (gamma_ig - 1)
        E    = rhoe + 0.5*rho*(vr^2 + vz^2 + vphi^2)
        U1, U2, U3, U4, U5 = rho, rho*vr, rho*vz, rho*vphi, E
        U6, U7 = rho*xi_O, rho*xi_Si

        rho2, vr2, vz2, vphi2, P2, xiO2, xiSi2, cs2, T2 =
            cons_to_prim_scalar(U1, U2, U3, U4, U5, U6, U7, gamma_ig)

        @test rho2  ≈ rho   rtol=1e-12
        @test vr2   ≈ vr    rtol=1e-12
        @test vz2   ≈ vz    rtol=1e-12
        @test vphi2 ≈ vphi  rtol=1e-12
        @test P2    ≈ P     rtol=1e-12
        @test xiO2  ≈ xi_O  rtol=1e-12
        @test xiSi2 ≈ xi_Si rtol=1e-12
        @test cs2   ≈ sqrt(gamma_ig * P / rho) rtol=1e-10
        @test T2    > 0
    end

    # -------------------------------------------------------------------------
    @testset "cons_to_prim_scalar Stage 1 EOS (gamma ≤ 0)" begin
        # Use gamma=0.0 (≤0 flag) to trigger Stage 1 EOS path.
        # Build a state at known (rho, T) and verify round-trip.
        rho   = Float64(1e6)
        T_in  = Float64(3e9)
        xi_O  = Float64(0.5)
        xi_Si = Float64(0.3)
        vr    = Float64(0)
        vz    = Float64(0)
        vphi  = Float64(0)

        P_in   = pressure(rho, T_in, xi_O, xi_Si)
        rhoe_in = internal_energy_density(rho, T_in, xi_O, xi_Si)
        E_in   = rhoe_in   # no kinetic energy

        rho2, vr2, vz2, vphi2, P2, xiO2, xiSi2, cs2, T2 =
            cons_to_prim_scalar(rho, rho*vr, rho*vz, rho*vphi, E_in,
                                rho*xi_O, rho*xi_Si, Float64(-1))

        @test rho2  ≈ rho   rtol=1e-12
        @test P2    ≈ P_in  rtol=1e-6
        @test T2    ≈ T_in  rtol=1e-6
        @test cs2   > 0
    end

    # -------------------------------------------------------------------------
    @testset "update_primitives! fills W on a small grid" begin
        grid = CylGrid(4, 4, Float64(1e8), Float64(1e8);
                       r_min=Float64(1e8), gamma=gamma_ig)
        nr_g = grid.nr + 2*NG
        nz_g = grid.nz + 2*NG

        U = zeros(Float64, NQ, nr_g, nz_g)
        rho0 = Float64(1e5)
        P0   = Float64(1e12)
        for j in 1:nz_g, i in 1:nr_g
            U[1, i, j] = rho0
            U[5, i, j] = P0 / (gamma_ig - 1)  # pure internal energy
        end

        W = allocate_primitives(U)
        @test size(W) == (NQW, nr_g, nz_g)

        update_primitives!(W, U, grid)

        # Check a few interior cells
        i0, j0 = NG+1, NG+1
        @test W[1, i0, j0] ≈ rho0   rtol=1e-12
        @test W[5, i0, j0] ≈ P0     rtol=1e-10
        @test W[8, i0, j0] ≈ sqrt(gamma_ig * P0 / rho0)  rtol=1e-10
        @test W[9, i0, j0] > 0
    end

    # -------------------------------------------------------------------------
    @testset "W[8]=cs everywhere positive for non-trivial state" begin
        grid = CylGrid(8, 8, Float64(1e8), Float64(1e8);
                       r_min=Float64(1e8), gamma=gamma_ig)
        nr_g = grid.nr + 2*NG
        nz_g = grid.nz + 2*NG

        U = zeros(Float64, NQ, nr_g, nz_g)
        for j in 1:nz_g, i in 1:nr_g
            U[1, i, j] = Float64(1e5 + 1e4*sin(Float64(i)))
            U[5, i, j] = Float64(1e12) / (gamma_ig - 1)
        end

        W = allocate_primitives(U)
        update_primitives!(W, U, grid)

        @test all(W[8, :, :] .> 0)  # cs > 0 everywhere
        @test all(W[1, :, :] .> 0)  # ρ > 0 everywhere
    end
end
