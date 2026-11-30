using Test

@testset "headless package load" begin
    @test !any(pkgid -> pkgid.name == "Plots", keys(Base.loaded_modules))

    using BBLJulia

    @test !any(pkgid -> pkgid.name == "Plots", keys(Base.loaded_modules))
    @test isnothing(Base.get_extension(BBLJulia, :BBLJuliaPlotsExt))
    @test isdefined(BBLJulia, :make_bbl_plots)
    @test_throws ArgumentError BBLJulia.make_bbl_plots(nothing)
end
