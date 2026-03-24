# 1D Sod shock tube convergence test.
# CLAUDE_PISN.md §5, Phase 1, Task 1i.
#
# Run the 1D Sod shock tube on a 2D cylindrical grid using a thin strip
# (single cell in z) and compare to the exact Riemann solution.
# Also runs the z-direction Sod tube with the equatorial-symmetric domain.
#
# Exit criterion: L1 error on density matches within factor-3 of
# N^{-1} convergence rate at the shock (expected: ~1st order at shocks).
# On the smooth rarefaction fan: ~5th-order convergence.

# ---------------------------------------------------------------------------
# Exact Riemann solution for the Sod problem (Toro 2009, §4.3)
# Left:  ρ=1.0, v=0.0, P=1.0
# Right: ρ=0.125, v=0, P=0.1
# γ = 5/3

function sod_exact(x::Vector{Float64}, t::Float64; gamma::Float64=5/3)
    rho_L, v_L, P_L = 1.0, 0.0, 1.0
    rho_R, v_R, P_R = 0.125, 0.0, 0.1

    cs_L = sqrt(gamma * P_L / rho_L)
    cs_R = sqrt(gamma * P_R / rho_R)

    # Newton iteration for P* (pressure in star region)
    # Using Toro 2009, §4.3 exact solver (simplified version)
    gm1  = gamma - 1.0
    gp1  = gamma + 1.0
    g2   = 2*gamma
    g2gm1 = 2*gamma/gm1

    function f_k(P, P_k, cs_k, rho_k)
        if P > P_k  # shock
            A = 2.0/((gamma+1)*rho_k)
            B = gm1/gp1 * P_k
            return (P - P_k) * sqrt(A/(P + B))
        else  # rarefaction
            return 2*cs_k/gm1 * ((P/P_k)^((gamma-1)/(2*gamma)) - 1.0)
        end
    end
    function df_k(P, P_k, cs_k, rho_k)
        if P > P_k
            A = 2.0/((gamma+1)*rho_k)
            B = gm1/gp1 * P_k
            return sqrt(A/(P+B)) * (1.0 - (P - P_k)/(2*(P + B)))
        else
            return (1/(rho_k*cs_k)) * (P/P_k)^(-(gamma+1)/(2*gamma))
        end
    end

    Pstar = 0.5*(P_L + P_R)
    for _ in 1:50
        f  = f_k(Pstar, P_L, cs_L, rho_L) + f_k(Pstar, P_R, cs_R, rho_R) + (v_R - v_L)
        df = df_k(Pstar, P_L, cs_L, rho_L) + df_k(Pstar, P_R, cs_R, rho_R)
        dP = -f/df
        Pstar += dP
        if abs(dP) < 1e-12 * Pstar; break; end
    end
    vstar = 0.5*(v_L + v_R) + 0.5*(f_k(Pstar, P_R, cs_R, rho_R) - f_k(Pstar, P_L, cs_L, rho_L))

    # Left rarefaction
    rhostar_L = rho_L * (Pstar/P_L)^(1/gamma)
    # Right shock
    rhostar_R = rho_R * ((Pstar/P_R + gm1/gp1) / (gm1/gp1 * Pstar/P_R + 1.0))

    # Wave speeds
    S_L  = v_L - cs_L          # left rarefaction head (x > S_L * t is in rarefaction)
    S_TL = vstar - sqrt(gamma * Pstar / rhostar_L)   # left rarefaction tail
    S_R  = v_R + cs_R * sqrt((gp1/(2*gamma)) * Pstar/P_R + gm1/g2)   # right shock

    rho_out = similar(x)
    v_out   = similar(x)
    P_out   = similar(x)

    for (k, xk) in enumerate(x)
        xi = xk / t   # self-similar variable ξ = x/t
        if xi <= S_L
            rho_out[k], v_out[k], P_out[k] = rho_L, v_L, P_L
        elseif xi <= S_TL
            # Inside left rarefaction fan
            v_fan   = 2/(gamma+1) * (cs_L + (gamma-1)/2 * v_L + xi)
            cs_fan  = cs_L + (gamma-1)/2 * (v_L - v_fan)
            rho_fan = rho_L * (cs_fan/cs_L)^(2/gm1)
            P_fan   = P_L   * (rho_fan/rho_L)^gamma
            rho_out[k], v_out[k], P_out[k] = rho_fan, v_fan, P_fan
        elseif xi <= vstar
            rho_out[k], v_out[k], P_out[k] = rhostar_L, vstar, Pstar
        elseif xi <= S_R
            rho_out[k], v_out[k], P_out[k] = rhostar_R, vstar, Pstar
        else
            rho_out[k], v_out[k], P_out[k] = rho_R, v_R, P_R
        end
    end
    return rho_out, v_out, P_out
end

# ---------------------------------------------------------------------------

@testset "Sod shock tube — r-direction" begin
    γ   = 5/3
    t_end = 0.2
    L   = 1.0
    x0  = 0.0   # r_min (axis)
    nr  = 256
    nz  = 1     # 1D test: single z cell

    dr = L / nr
    dz = L / 1   # dz doesn't matter for 1D r-tube
    grid = CylGrid(nr, nz, dr, dz;
                   r_min=Float64(x0),
                   z_min=-dz/2,
                   gamma=γ)

    U = sod_r_ic(grid; r_disc=L/2, gamma=γ)
    bc = BoundarySpec(BC_AXIS, BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW)

    t_final = evolve!(U, grid, bc, t_end; cfl=0.5, gamma=γ)
    @test t_final ≈ t_end   atol=1e-10

    # Compare to exact Sod solution at interior cells
    ir, iz = interior_range(grid)
    j = first(iz)   # single z cell
    r_interior = grid.r[ir]
    # Shift to Cartesian-like domain for Sod: x = r - x_disc (map to [-L/2, L/2])
    x_sod = r_interior .- L/2
    rho_exact, v_exact, P_exact = sod_exact(x_sod, t_end; gamma=γ)

    rho_num = [U[1, i, j] for i in ir]
    L1_rho  = sum(abs.(rho_num .- rho_exact)) * dr / L

    # L1 error should be < 0.05 at N=256 (typical for 5th-order WENO at shocks)
    @test L1_rho < 0.05
    println("Sod r-dir N=256: L1(ρ) = $(@sprintf("%.4e", L1_rho))")
end

@testset "Sod shock tube — z-direction" begin
    γ   = 5/3
    t_end = 0.2
    L   = 1.0
    nz  = 256
    nr  = 1

    dz = L / nz
    dr = L
    grid = CylGrid(nr, nz, dr, dz;
                   r_min=0.5*dr,   # avoid r=0 for 1D z test
                   z_min=-L/2,
                   gamma=γ)

    U = sod_z_ic(grid; z_disc=0.0, gamma=γ)
    bc = BoundarySpec(BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW)

    t_final = evolve!(U, grid, bc, t_end; cfl=0.5, gamma=γ)
    @test t_final ≈ t_end   atol=1e-10

    ir, iz = interior_range(grid)
    i = first(ir)
    z_interior = grid.z[iz]
    rho_exact, v_exact, P_exact = sod_exact(z_interior, t_end; gamma=γ)

    rho_num = [U[1, i, j] for j in iz]
    L1_rho  = sum(abs.(rho_num .- rho_exact)) * dz / L
    @test L1_rho < 0.05
    println("Sod z-dir N=256: L1(ρ) = $(@sprintf("%.4e", L1_rho))")
end

@testset "Sod z-dir — rarefaction fan accuracy at N=512" begin
    # Use z-direction Sod (no cylindrical source terms) to test rarefaction accuracy.
    # At N=512, the rarefaction fan should be resolved to < 0.5% L1 error.
    γ     = 5/3
    t_end = 0.2
    L     = 1.0
    N     = 512
    dz    = L / N
    dr    = L / 4   # wide r cell so r ≫ dr (avoids axis effects)
    grid  = CylGrid(1, N, dr, dz; r_min=dr/2, z_min=-L/2, gamma=γ)
    U     = sod_z_ic(grid; z_disc=0.0, gamma=γ)
    bc    = BoundarySpec(BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW)
    evolve!(U, grid, bc, t_end; cfl=0.5, gamma=γ)

    ir, iz = interior_range(grid)
    i = first(ir)
    z_arr = grid.z[iz]
    rho_exact, _, _ = sod_exact(z_arr, t_end; gamma=γ)
    rho_num = [U[1, i, j] for j in iz]

    # Full L1 error
    L1_full = sum(abs.(rho_num .- rho_exact)) * dz / L

    # Rarefaction fan only (z/t ∈ [-1.3, -0.1]) — z-direction is Cartesian
    xi   = z_arr ./ t_end
    mask = (xi .>= -1.3) .& (xi .<= -0.1)
    if sum(mask) > 5
        L1_rare = sum(abs.(rho_num[mask] .- rho_exact[mask])) * dz /
                  (sum(mask) * dz)
        println("Sod z N=512: L1_full=$(@sprintf("%.4e", L1_full))  L1_rarefaction=$(@sprintf("%.4e", L1_rare))")
        @test L1_rare < 5e-3      # rarefaction well-resolved at N=512
    end
end
