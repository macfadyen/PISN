using Test
using PISN
using Printf   # stdlib — always available

@testset "PISN Phase 1 test suite" begin
    include("test_eos.jl")
    include("test_weno5z.jl")
    include("test_riemann.jl")
    include("test_sod.jl")
end
