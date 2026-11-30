using Test

# Provide a lightweight package-directory trigger with Plots' real UUID. This
# tests Julia's extension loading and method registration without initializing
# GR, Qt, or any other graphics backend on CI workers.
pushfirst!(LOAD_PATH, joinpath(@__DIR__, "fixtures"))

using BBLJulia

@testset "optional Plots extension" begin
    @test isnothing(Base.get_extension(BBLJulia, :BBLJuliaPlotsExt))

    using Plots

    ext = Base.get_extension(BBLJulia, :BBLJuliaPlotsExt)
    @test ext !== nothing
    cfg = BBLJulia.get_params(
        rlnfirms = 2,
        kmax = 2,
        entry_k = 2,
        numtimes = 3,
        subsamplen = 1,
        bootstrap_block_length = 2,
    )
    data = BBLJulia.BBLData(2, 3, cfg.wmax, cfg.kmax)
    signature = (
        typeof(data),
        Matrix{Float64},
        Matrix{Float64},
        typeof(cfg),
    )
    @test which(BBLJulia.make_bbl_plots, signature).module === ext
end
