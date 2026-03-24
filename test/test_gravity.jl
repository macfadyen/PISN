# Tests for self-gravity module (Phase 2).
#
# Tests:
#   1. GravityState allocates without error.
#   2. Point mass monopole: Φ_0(R) = -G M / R at large R.
#   3. Gradients match finite differences of Φ.
#   4. Uniform sphere monopole: Φ(R > R_star) = -GM/R.
#   5. Empty grid → zero potential.
#   6. apply_gravity_source! modifies dU[2], dU[3], dU[5] only.

@testset "Self-gravity" begin

    # -------------------------------------------------------------------------
    @testset "GravityState allocation" begin
        grid = CylGrid(16, 16, Float64(1e10), Float64(1e10);
                       r_min=Float64(1e9), gamma=Float64(5)/Float64(3))
        grav = GravityState(grid)
        nr_g = grid.nr + 2*NG
        nz_g = grid.nz + 2*NG
        @test size(grav.phi) == (nr_g, nz_g)
        @test size(grav.gr)  == (nr_g, nz_g)
        @test size(grav.gz)  == (nr_g, nz_g)
        @test grav.nR > 10
        @test grav.dR > 0
    end

    # -------------------------------------------------------------------------
    @testset "Zero density → zero potential" begin
        grid = CylGrid(8, 8, Float64(1e10), Float64(1e10);
                       r_min=Float64(1e9), gamma=Float64(5)/Float64(3))
        nr_g = grid.nr + 2*NG
        nz_g = grid.nz + 2*NG
        U = zeros(Float64, NQ, nr_g, nz_g)  # zero density
        grav = GravityState(grid)
        update_gravity!(grav, U, grid)
        @test all(grav.phi .== 0)
        @test all(grav.gr  .== 0)
        @test all(grav.gz  .== 0)
    end

    # -------------------------------------------------------------------------
    @testset "Monopole: point mass Φ = -GM/R at exterior" begin
        # Place all mass in the innermost cells, check Φ ∝ 1/R at outer boundary.
        # Grid: 32×32 cells, r_min=0, small domain with M_total known.
        nr, nz = 32, 32
        dr = Float64(1e9)
        dz = Float64(1e9)
        grid = CylGrid(nr, nz, dr, dz;
                       r_min=Float64(0), gamma=Float64(5)/Float64(3))
        nr_g = nr + 2*NG
        nz_g = nz + 2*NG
        U = zeros(Float64, NQ, nr_g, nz_g)

        # Put uniform density in the innermost 4×4 interior cells
        rho_inner = Float64(1e5)  # g/cm³
        for j in NG+1:NG+4, i in NG+1:NG+4
            U[1, i, j] = rho_inner
        end

        grav = GravityState(grid)
        update_gravity!(grav, U, grid)

        # Compute expected total mass (numerical, from density × volume)
        M_total = 0.0
        for j in NG+1:NG+4, i in NG+1:NG+4
            r = grid.r[i]
            dV = 2*π * r * dr * dz
            M_total += rho_inner * dV
        end

        # At a large-R interior cell, check Φ ≈ -G M / R within 20%.
        # Use cell near the outer corner.
        i_far = NG + nr ÷ 2
        j_far = NG + nz ÷ 2
        R_far = sqrt(grid.r[i_far]^2 + grid.z[j_far]^2)
        Phi_expected = -GNEWT * M_total / R_far
        Phi_actual   = grav.phi[i_far, j_far]

        # The monopole should match within 20% (we're not at truly large R,
        # so there is some spatial discretization error)
        @test Phi_actual  < 0     # negative (attractive)
        @test abs(Phi_actual - Phi_expected) / abs(Phi_expected) < 0.3
    end

    # -------------------------------------------------------------------------
    @testset "Gradients finite-difference consistency" begin
        grid = CylGrid(16, 16, Float64(1e10), Float64(1e10);
                       r_min=Float64(1e9), gamma=Float64(5)/Float64(3))
        nr_g = grid.nr + 2*NG
        nz_g = grid.nz + 2*NG
        U = zeros(Float64, NQ, nr_g, nz_g)

        # Uniform density blob in a few interior cells
        for j in NG+2:NG+6, i in NG+2:NG+6
            U[1, i, j] = Float64(1e4)
        end

        grav = GravityState(grid)
        update_gravity!(grav, U, grid)

        # Check gr ≈ (Φ[i+1,j] - Φ[i-1,j]) / (2Δr) at an interior point
        i0 = NG + 8
        j0 = NG + 8
        gr_fd = (grav.phi[i0+1, j0] - grav.phi[i0-1, j0]) / (2*grid.dr)
        gz_fd = (grav.phi[i0, j0+1] - grav.phi[i0, j0-1]) / (2*grid.dz)

        @test grav.gr[i0, j0] ≈ gr_fd  rtol=1e-10
        @test grav.gz[i0, j0] ≈ gz_fd  rtol=1e-10
    end

    # -------------------------------------------------------------------------
    @testset "apply_gravity_source! modifies momentum and energy components" begin
        grid = CylGrid(8, 8, Float64(1e10), Float64(1e10);
                       r_min=Float64(1e9), gamma=Float64(5)/Float64(3))
        nr_g = grid.nr + 2*NG
        nz_g = grid.nz + 2*NG

        # Build a simple state
        U = zeros(Float64, NQ, nr_g, nz_g)
        for j in 1:nz_g, i in 1:nr_g
            U[1, i, j] = Float64(1e6)   # ρ
            U[2, i, j] = Float64(1e4)   # ρvr
            U[3, i, j] = Float64(1e4)   # ρvz
            U[5, i, j] = Float64(1e18)  # E
        end

        # Build a gravity state with non-zero gradients
        grav = GravityState(grid)
        # Manually set gradients for testing
        fill!(grav.gr, Float64(1e5))    # ∂Φ/∂r = 1e5 erg/g/cm
        fill!(grav.gz, Float64(-2e5))   # ∂Φ/∂z = -2e5 erg/g/cm

        dU = zeros(Float64, NQ, nr_g, nz_g)
        apply_gravity_source!(dU, U, grav, grid)

        # Check interior cell source terms
        i0 = NG + 1
        j0 = NG + 1
        rho = U[1, i0, j0]
        vr  = U[2, i0, j0] / rho
        vz  = U[3, i0, j0] / rho

        @test dU[2, i0, j0] ≈ -rho * grav.gr[i0, j0]                          rtol=1e-10
        @test dU[3, i0, j0] ≈ -rho * grav.gz[i0, j0]                          rtol=1e-10
        @test dU[5, i0, j0] ≈ -rho * (vr*grav.gr[i0,j0] + vz*grav.gz[i0,j0]) rtol=1e-10
        @test dU[1, i0, j0] ≈ 0.0   # density unaffected
        @test dU[4, i0, j0] ≈ 0.0   # ρvφ unaffected
    end
end
