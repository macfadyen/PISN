# test_rotating_equil.jl — Phase 1m: v_φ equation and angular momentum conservation
#
# Tests that the cylindrical v_φ (azimuthal momentum) equation and centrifugal
# source term are implemented correctly.
#
# Setup:
#   Uniform solid-body rotating fluid: ρ=ρ₀, P=P₀ (uniform), v_φ = Ω r, v_r = v_z = 0.
#
# This is NOT an equilibrium state (centrifugal force is unbalanced), but it
# provides exact, analytically known initial rates of change:
#
#   ∂(ρ v_r)/∂t = ρ v_φ²/r = ρ Ω² r   (centrifugal source, after P/r cancellation)
#   ∂(ρ v_φ)/∂t = 0                    (v_r = 0 ⟹ no Coriolis source)
#
# Tests:
#   A. IC validity: v_φ = Ωr stored correctly in U[4] = ρ v_φ.
#   B. Centrifugal source: one RK3 step, ∂v_r/∂t agrees with Ω²r to < 5%.
#   C. Angular momentum conservation: L = ∫ ρ v_φ r dV conserved to < 5%
#      over a very short evolution (2% of sound-crossing time), during which
#      virtually no material reaches the outflow boundaries.

import Statistics: mean

@testset "Phase 1m: v_φ equation and angular momentum" begin

    γ     = 5.0/3.0
    nr    = 16
    nz    = 16
    dr    = Float64(0.5)
    dz    = Float64(0.5)
    r_min = Float64(5.0)    # large r_min → 1/r terms are ~10%; well-resolved
    z_min = Float64(-4.0)
    Ω     = Float64(0.3)    # rad/s (solid-body rotation rate)

    grid = CylGrid(nr, nz, dr, dz; r_min=r_min, z_min=z_min, gamma=γ)

    # Uniform rotating fluid
    ρ₀   = Float64(1.0)
    P₀   = Float64(10.0)    # high P → cs ≈ 4.1, Mach = v_φ/cs ≪ 1 (subsonic)
    nr_g = nr + 2*NG
    nz_g = nz + 2*NG

    U = zeros(Float64, NQ, nr_g, nz_g)
    for j in 1:nz_g, i in 1:nr_g
        r = grid.r[i]
        U[:, i, j] .= ideal_prim_to_cons(ρ₀, 0.0, 0.0, Ω*r, P₀; gamma=γ)
    end

    bc = BoundarySpec(BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW)

    # -------------------------------------------------------------------
    @testset "A: IC — v_φ = Ωr stored correctly" begin
        ir, iz = interior_range(grid)
        all_ok = true
        for i in ir, j in iz
            r    = grid.r[i]
            vphi = U[4, i, j] / max(U[1, i, j], Float64(1e-30))
            all_ok = all_ok && abs(vphi / (Ω * r) - 1.0) < Float64(1e-10)
        end
        @test all_ok
    end

    # -------------------------------------------------------------------
    # Test B: centrifugal source accuracy.
    # For a uniform state with v_r = 0:
    #   flux divergence of (ρ v_r² + P) in r = P/r  (exact on discrete grid)
    #   geometric source = (P + ρ v_φ²) / r
    #   net ∂(ρ v_r)/∂t = ρ v_φ²/r = ρ Ω² r
    # Take one RK3 step with tiny dt so higher-order terms are negligible.
    @testset "B: Centrifugal source — ∂v_r/∂t ≈ Ω²r" begin
        Uc  = copy(U)
        dt  = Float64(1e-5)
        U1b, U2b, dUb, Frb, Fzb, Wb = allocate_work_buffers(Uc)
        rk3_step!(Uc, U1b, U2b, dUb, Frb, Fzb, Wb, grid, bc, dt, γ;
                  rho_floor=Float64(1e-30), P_floor=Float64(1e-40))

        ir, iz = interior_range(grid)
        j0 = iz[div(length(iz), 2)]   # mid-z interior cell
        max_rel_err = 0.0
        for i in ir
            r              = grid.r[i]
            Δvr_expected   = Ω^2 * r * dt          # centrifugal acceleration × dt
            Δvr_actual     = Uc[2, i, j0] / max(Uc[1, i, j0], Float64(1e-30))
            rel_err        = abs(Δvr_actual - Δvr_expected) / abs(Δvr_expected)
            max_rel_err    = max(max_rel_err, rel_err)
        end
        @printf("  Centrifugal source: max rel.err = %.4f\n", max_rel_err)
        @test max_rel_err < 0.05
    end

    # -------------------------------------------------------------------
    # Test C: angular momentum conservation.
    # Evolve for 2% of sound-crossing time.  At this scale, material moves
    # ≪ 1 cell; outflow losses are negligible and L should be conserved to ≪ 1%.
    @testset "C: Angular momentum conserved (< 5%)" begin
        Uc = copy(U)
        ir, iz = interior_range(grid)

        L_func(arr) = sum(arr[4, i, j] * grid.r[i] * 2π * dr * dz
                          for i in ir, j in iz)
        L0 = L_func(Uc)

        cs0     = sqrt(γ * P₀ / ρ₀)                  # ≈ 4.08
        t_cross = Float64(nr * dr) / cs0              # sound-crossing time ≈ 1.96 s
        t_short = Float64(0.02) * t_cross             # 2% → material moves < 0.01 cells

        evolve!(Uc, grid, bc, t_short; cfl=Float64(0.4), gamma=γ)
        L_f = L_func(Uc)

        rel_err = abs(L_f - L0) / abs(L0)
        @printf("  L0 = %.4e   L_f = %.4e   rel.err = %.4f\n", L0, L_f, rel_err)
        @test rel_err < 0.05
    end

end
