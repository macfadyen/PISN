# Tests for WENO5-Z reconstruction.
# CLAUDE_PISN.md §1.2, Phase 1b.
#
# Tests:
#   1. Reduce to 5th-order linear interpolation on smooth data.
#   2. Monotone near discontinuities (no new extrema introduced).
#   3. WENO-Z weights: τ5 = 0 on smooth stencil → uniform WENO-Z weights = optimal.

@testset "WENO5-Z — smooth polynomial (cell averages)" begin
    # WENO5 is designed for cell averages. For f(x) = x², the cell average
    # (∫_[xi-dx/2, xi+dx/2] x² dx) / dx = xi² + dx²/12.
    # The interface value is (x_i + dx/2)².
    # At dx=0.1 with cells at -0.2,-0.1,0,0.1,0.2, interface at 0.05:
    dx = 0.1
    cell_avg2(xi) = xi^2 + dx^2/12.0       # cell average of x² around center xi
    xs_cells = [-2, -1, 0, 1, 2] .* dx
    avgs = cell_avg2.(xs_cells)

    x_iface = 0.5 * dx           # interface between cells 3 (x=0) and 4 (x=0.1)
    f_exact = x_iface^2          # exact f at the interface

    # Left reconstruction: should be very close to f(x_iface)
    fL = weno5z_left(avgs[1], avgs[2], avgs[3], avgs[4], avgs[5])
    @test fL ≈ f_exact   rtol=0.001   # within 0.1% for quadratic on dx=0.1 grid
end

@testset "WENO5-Z — constant field" begin
    # Constant field: reconstruct exactly = constant.
    c = 3.14159
    for _ in 1:10
        fL = weno5z_left(c, c, c, c, c)
        fR = weno5z_right(c, c, c, c, c)
        @test fL ≈ c   atol=1e-14
        @test fR ≈ c   atol=1e-14
    end
end

@testset "WENO5-Z — weights sum to 1" begin
    # WENO weights are a convex combination → sum to 1.
    import PISN: wenoz_weights
    β0, β1, β2 = 1.0, 2.0, 0.5
    d0, d1, d2 = 0.1, 0.6, 0.3
    ω0, ω1, ω2 = wenoz_weights(β0, β1, β2, d0, d1, d2)
    @test ω0 + ω1 + ω2 ≈ 1.0   atol=1e-14
    @test ω0 >= 0 && ω1 >= 0 && ω2 >= 0
end

@testset "WENO5-Z — no new extrema near discontinuity" begin
    # Step function: left cells = 0, right cells = 1.
    fL = weno5z_left(0.0, 0.0, 0.0, 1.0, 1.0)
    fR = weno5z_right(0.0, 0.0, 1.0, 1.0, 1.0)
    @test fL >= 0.0
    @test fL <= 1.0
    @test fR >= 0.0
    @test fR <= 1.0
end

@testset "WENO5-Z — convergence (5th order on smooth test)" begin
    # Test 5th-order convergence on f(x) = sin(2πx) over [0,1] with periodic BCs.
    # Reconstruct at x = 0.5/N (first interface) as a function of N.
    # Error should scale as N^{-5}.
    function weno_error(N::Int)
        dx = 1.0 / N
        # Cell centers: x_i = (i - 0.5)*dx for i = 1..N+
        # For weno5z_left(f[1]..f[5]), the stencil is cells i-2..i+2 with i=3 (0-indexed: cell 3)
        # Cell 3 center: x_3 = 2.5*dx  → interface at x = 3.0*dx (between cells 3 and 4)
        x_iface = 3.0 * dx
        xs = [(i - 0.5)*dx for i in 1:N+6]
        # Cell averages of sin(2πx)
        f_avg = [(cos(2π*(xs[k]-dx/2)) - cos(2π*(xs[k]+dx/2))) / (2π*dx)
                 for k in 1:length(xs)]

        fL = weno5z_left(f_avg[1], f_avg[2], f_avg[3], f_avg[4], f_avg[5])
        f_exact = sin(2π * x_iface)
        return abs(fL - f_exact)
    end

    N_vals = [16, 32, 64, 128]
    errs   = weno_error.(N_vals)

    # Compute convergence rates
    rates = [log(errs[k]/errs[k+1]) / log(2.0) for k in 1:length(errs)-1]
    @test all(rates .> 4.0)   # should be ~5th order
end

@testset "WENO5-Z — characteristic round-trip" begin
    # Project a deviation vector to characteristic space and back.
    rho, cs = 1.0, 1.5
    drho, dvn, dvt, dP = 0.1, 0.2, -0.05, 0.3

    w1, w2, w3, w4 = project_to_char(drho, dvn, dvt, dP, rho, cs)
    drho2, dvn2, dvt2, dP2 = project_from_char(w1, w2, w3, w4, rho, cs)

    @test drho2 ≈ drho   rtol=1e-12
    @test dvn2  ≈ dvn    rtol=1e-12
    @test dvt2  ≈ dvt    rtol=1e-12
    @test dP2   ≈ dP     rtol=1e-12
end
