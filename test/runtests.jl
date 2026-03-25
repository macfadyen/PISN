using Test
using PISN
using Printf   # stdlib — always available

@testset "PISN Phase 1 test suite" begin
    include("test_eos.jl")
    include("test_weno5z.jl")
    include("test_riemann.jl")
    include("test_sod.jl")
    include("test_rt.jl")
    include("test_rotating_equil.jl")
end

@testset "PISN Phase 2 test suite" begin
    include("test_primitives.jl")
    include("test_burning.jl")
    include("test_gravity.jl")
    include("test_hydrostatic.jl")
    include("test_detonation.jl")
    include("test_pisn_1d.jl")
end
