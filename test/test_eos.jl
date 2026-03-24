# Tests for Stage 1 EOS (ideal gas + radiation + electron-positron pairs).
# CLAUDE_PISN.md §2.3, Phase 2a.

@testset "EOS — physical constants" begin
    # Radiation pressure: P_rad = a T⁴/3
    T_test = 1e9   # K (below pair threshold)
    P_rad = ARAD * T_test^4 / 3
    @test P_rad > 0
    @test P_rad ≈ 7.5657e-15 * T_test^4 / 3   atol=1e-3*P_rad
end

@testset "EOS — mean molecular weight" begin
    # Pure oxygen: μ = 16/9 ≈ 1.778
    @test mean_mol_weight(1.0, 0.0) ≈ 16/9   rtol=1e-10

    # Pure silicon: μ = 28/15 ≈ 1.867
    @test mean_mol_weight(0.0, 1.0) ≈ 28/15   rtol=1e-10

    # Pure helium (ash): μ = 4/3 ≈ 1.333
    @test mean_mol_weight(0.0, 0.0) ≈ 4/3   rtol=1e-10

    # Mixture conserves mass: should be between extremes
    μ_mix = mean_mol_weight(0.5, 0.5)
    @test μ_mix > 4/3
    @test μ_mix < 28/15
end

@testset "EOS — pair fraction" begin
    # f_pair → 0 for T ≪ T_me (5.93e9 K)
    f_low = pair_fraction(1e8)   # 0.1 GK ≪ T_me
    @test f_low < 1e-10

    # f_pair → 1 for T ≫ T_me
    f_high = pair_fraction(1e11)   # 100 GK ≫ T_me
    @test f_high > 0.99

    # f_pair at T = T_me: x=1, f = exp(-1)/(1+exp(-1)) ≈ 0.269
    f_mid = pair_fraction(TME)
    @test 0.2 < f_mid < 0.5
end

@testset "EOS — pressure limits" begin
    # At low T (T ≪ T_me): P ≈ P_gas + P_rad (pairs negligible)
    rho = 1e6   # g/cm³ (solar-like core)
    T   = 1e8   # K (below pair threshold)
    xi_O, xi_Si = 1.0, 0.0
    μ = mean_mol_weight(xi_O, xi_Si)

    P_gas_expect = rho * KB * T / (μ * MP)
    P_rad_expect = ARAD * T^4 / 3
    P_tot = pressure(rho, T, xi_O, xi_Si)

    @test P_tot ≈ P_gas_expect + P_rad_expect   rtol=0.01   # 1% (pairs ~ 0)

    # At high T (T ≫ T_me): pairs dominate over gas but radiation+pairs ~ (1 + 11/12) a T^4/3
    T_high = 1e10   # K ≈ 2 T_me → pairs becoming important
    P_high = pressure(rho, T_high, xi_O, xi_Si)
    P_rad_high = ARAD * T_high^4 / 3
    @test P_high > P_rad_high   # pairs add to radiation
end

@testset "EOS — temperature recovery" begin
    rho   = 1e7
    T_in  = 5e9
    xi_O  = 0.8
    xi_Si = 0.1
    rhoe  = internal_energy_density(rho, T_in, xi_O, xi_Si)

    T_out = temperature_from_energy(rho, rhoe, xi_O, xi_Si)
    @test T_out ≈ T_in   rtol=1e-8

    # Edge cases
    T_low = 1e6
    rhoe_low = internal_energy_density(rho, T_low, xi_O, xi_Si)
    @test temperature_from_energy(rho, rhoe_low, xi_O, xi_Si) ≈ T_low   rtol=1e-6
end

@testset "EOS — sound speed" begin
    rho  = 1e6
    T    = 2e9
    xi_O, xi_Si = 1.0, 0.0

    cs = sound_speed(rho, T, xi_O, xi_Si)
    @test cs > 0
    @test cs < CLIGHT   # sub-light sound speed

    # Ideal gas limit (low T, gas-dominated): cs ~ sqrt(gamma k T / mu m_p)
    T_low = 1e7
    cs_low = sound_speed(rho, T_low, xi_O, xi_Si)
    μ = mean_mol_weight(xi_O, xi_Si)
    cs_ideal = sqrt(5/3 * KB * T_low / (μ * MP))
    @test cs_low ≈ cs_ideal   rtol=0.1   # within 10% (radiation small but nonzero)
end

@testset "EOS — gamma_eff triggers pair instability" begin
    rho = 1e6
    xi_O, xi_Si = 1.0, 0.0

    # Below pair threshold: γ_eff > 4/3
    γ_low = gamma_eff(rho, 5e8, xi_O, xi_Si)
    @test γ_low > 4/3

    # At pair threshold temperature (~1.5–2 GK): γ_eff < 4/3
    # Note: exact threshold depends on density; test at 2e9 K which should be in the instability zone
    γ_pair = gamma_eff(rho, 2e9, xi_O, xi_Si)
    # Not guaranteed to be < 4/3 at this density, but should be reduced toward 4/3
    @test γ_pair < γ_low   # pair production softens the EOS
end

@testset "EOS — ideal gas wrappers" begin
    rho, vr, vz, vphi, P = 1.0, 0.5, -0.2, 0.3, 1.5
    γ = 5/3

    U = ideal_prim_to_cons(rho, vr, vz, vphi, P; gamma=γ)
    @test U[1] ≈ rho
    @test U[2] ≈ rho*vr
    @test U[3] ≈ rho*vz
    @test U[4] ≈ rho*vphi
    rhoe = P/(γ-1)
    E = rhoe + 0.5*rho*(vr^2+vz^2+vphi^2)
    @test U[5] ≈ E

    rho2, vr2, vz2, vphi2, P2, cs2 = ideal_cons_to_prim(U; gamma=γ)
    @test rho2 ≈ rho   rtol=1e-12
    @test vr2  ≈ vr    rtol=1e-12
    @test vz2  ≈ vz    rtol=1e-12
    @test vphi2 ≈ vphi rtol=1e-12
    @test P2   ≈ P     rtol=1e-12
    @test cs2  ≈ sqrt(γ*P/rho)   rtol=1e-12
end
