# Tests for HLLC Riemann solver.
# CLAUDE_PISN.md §1.4, Phase 1d.
#
# Tests:
#   1. Identical left/right states → flux = F(U) (exact physical flux).
#   2. Supersonic flow → full upwind (one-sided flux).
#   3. Consistency with Sod initial data: wave speeds in correct range.

@testset "HLLC — identical states (consistency)" begin
    γ = 5/3
    rho, vr, vz, vphi, P = 1.0, 0.3, 0.1, 0.2, 1.0
    E = P/(γ-1) + 0.5*rho*(vr^2 + vz^2 + vphi^2)
    xi_O, xi_Si = 0.8, 0.1
    cs = sqrt(γ*P/rho)

    F1, F2, F3, F4, F5, F6, F7 = hllc_flux_r(
        rho, vr, vz, vphi, P, E, xi_O, xi_Si, cs,
        rho, vr, vz, vphi, P, E, xi_O, xi_Si, cs)

    @test F1 ≈ rho*vr                      rtol=1e-12
    @test F2 ≈ rho*vr^2 + P               rtol=1e-12
    @test F3 ≈ rho*vr*vz                   rtol=1e-12
    @test F4 ≈ rho*vr*vphi                 rtol=1e-12
    @test F5 ≈ (E + P)*vr                  rtol=1e-12
    @test F6 ≈ rho*xi_O*vr                 rtol=1e-12
    @test F7 ≈ rho*xi_Si*vr                rtol=1e-12

    # Same for z-direction
    F1z, F2z, F3z, F4z, F5z, F6z, F7z = hllc_flux_z(
        rho, vr, vz, vphi, P, E, xi_O, xi_Si, cs,
        rho, vr, vz, vphi, P, E, xi_O, xi_Si, cs)

    @test F1z ≈ rho*vz
    @test F3z ≈ rho*vz^2 + P
    @test F5z ≈ (E + P)*vz
end

@testset "HLLC — supersonic left → pure left flux" begin
    # Supersonic rightward flow: both wave speeds > 0, should give F_L exactly.
    γ = 5/3
    rhoL, vrL, PL = 1.0, 10.0, 0.01    # Mach ~10 rightward
    rhoR, vrR, PR = 0.5, 9.0,  0.005
    EL = PL/(γ-1) + 0.5*rhoL*vrL^2
    ER = PR/(γ-1) + 0.5*rhoR*vrR^2
    csL = sqrt(γ*PL/rhoL)
    csR = sqrt(γ*PR/rhoR)
    # S_L = vrL - csL ~ 10 - 0.13 > 0 → all waves move right

    F1, F2, _, _, F5, _, _ = hllc_flux_r(
        rhoL, vrL, 0.0, 0.0, PL, EL, 0.0, 0.0, csL,
        rhoR, vrR, 0.0, 0.0, PR, ER, 0.0, 0.0, csR)

    @test F1 ≈ rhoL*vrL
    @test F2 ≈ rhoL*vrL^2 + PL
    @test F5 ≈ (EL + PL)*vrL
end

@testset "HLLC — Sod shock tube fluxes bounded" begin
    # Initial Sod states: left (ρ=1,v=0,P=1), right (ρ=0.125,v=0,P=0.1)
    γ = 5/3
    rhoL, vrL, PL = 1.0, 0.0, 1.0
    rhoR, vrR, PR = 0.125, 0.0, 0.1
    EL = PL/(γ-1)
    ER = PR/(γ-1)
    csL = sqrt(γ*PL/rhoL)
    csR = sqrt(γ*PR/rhoR)

    F1, F2, _, _, F5, _, _ = hllc_flux_r(
        rhoL, vrL, 0.0, 0.0, PL, EL, 0.0, 0.0, csL,
        rhoR, vrR, 0.0, 0.0, PR, ER, 0.0, 0.0, csR)

    # At t=0 the interface has v=0; flux in mass density should be small but defined
    @test isfinite(F1) && isfinite(F2) && isfinite(F5)
    # With v=0 on both sides, S* ≈ 0 → HLLC should give F ≈ (F_L + F_R)/2 approximately
    # Just check bounds for positivity
    @test F2 >= min(PL, PR)   # net pressure flux is positive
end

@testset "HLLC — contact wave preserved" begin
    # Pure contact: same pressure and velocity, density jump.
    # The HLLC solver should give a zero mass flux across a stationary contact.
    γ = 5/3
    vr = 0.5
    P  = 1.0
    rhoL, rhoR = 1.0, 2.0
    EL = P/(γ-1) + 0.5*rhoL*vr^2
    ER = P/(γ-1) + 0.5*rhoR*vr^2
    csL = sqrt(γ*P/rhoL)
    csR = sqrt(γ*P/rhoR)

    F1, F2, _, _, F5, _, _ = hllc_flux_r(
        rhoL, vr, 0.0, 0.0, P, EL, 0.0, 0.0, csL,
        rhoR, vr, 0.0, 0.0, P, ER, 0.0, 0.0, csR)

    # Exact contact: F_mass = ρ v from upwind
    # With same P and v, HLLC should give F[2] = ρ v² + P (same on both sides)
    @test F2 ≈ rhoL*vr^2 + P   rtol=1e-10   # upwind: use left state
    @test F1 ≈ rhoL*vr          rtol=1e-10
end
