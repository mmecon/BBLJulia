module ConfidenceRegionTests
using Test, BBLJulia, Random, Statistics, LinearAlgebra, SparseArrays, Serialization, TOML
const CR=BBLJulia.ConfidenceRegions
const EW=BBLJulia.ExactW
const WP=BBLJulia.WProc
const BS=BBLJulia.BBLStateSpace

@testset "exact W evaluation has analytic discounted payoffs" begin
    cfg=get_params(rlnfirms=2,kmax=3,entry_k=2,betad=.9)
    n=cfg.wmax
    p=WP.WSimParams(2,3,2,10,5,.9,[0.,0.],zeros(2,n),zeros(2,n),fill(2.,2,n),zeros(n))
    V=EW.exact_policy_value(p)
    state=[2,1]; row=(BS.encode(state,BS.gen_binom_matrix(2,3),2)-1)*2+1
    @test V[row,:] ≈ [20.,0.,0.] atol=1e-12
    @test EW.exact_policy_value(p;horizon=5)[row,:] ≈ [2*sum(0.9 .^ (0:4)),0.,0.]
    W=EW.exact_wvector([0.,.3,0.],[.75,0.,0.],fill(state,3),ones(Int,3),p)
    @test W[1,:] ≈ [20.,0.,-1.]
    @test W[2,:] ≈ [0.,-3.,0.]
    @test W[3,:] == zeros(3)
    # Deterministic paths permit a numerical equality check with the original
    # finite-horizon W law, independent of a Monte Carlo error tolerance.
    exact=EW.exact_wvector([.3],[0.],[state],[1],p;horizon=5)
    simulated,_=WP.wmaker(.3,0.,state,1,p,BS.gen_binom_matrix(2,3);rng=MersenneTwister(1))
    @test vec(exact) ≈ simulated atol=1e-13
    @test_throws ArgumentError EW.exact_policy_value(p;horizon=0)
end

@testset "Bellman refinement repairs an inaccurate factorization result" begin
    P=sparse([.5 .5; .25 .75]); R=[2. 0. 1.; 1. 3. 0.]
    truth=(I-.9*Matrix(P))\R
    value=truth .+ 1e-5
    EW._refine_policy_value!(value,P,R,.9)
    @test value ≈ truth rtol=2e-11
    @test maximum(abs.(value-R-.9*P*value))<=1e-12*maximum(abs,value)
    # Already accurate outputs are unchanged, including existing study draws.
    before=copy(truth)
    EW._refine_policy_value!(truth,P,R,.9)
    @test truth==before
end

@testset "criterion inversion preserves flat and set-identified regions" begin
    W=[-1.31 -1. 0.; 1.39 1. 0.]
    r=CR.region_from_moments(W,fill(W,20);sample_size=100,subsample_size=20,
                             lower=[0.,0.],upper=[3.,10.])
    @test confidence_test(r,[1.35,9.]).accepted
    @test !confidence_test(r,[1.,6.]).accepted
    @test !confidence_test(r,[1.35,11.]).accepted
    @test confidence_test(r,[1.35,9.]).critical_value==0
    # Neither endpoint of the containing xi cell is accepted. The projection
    # must still retain the whole between-grid feasible interval.
    projection=project_region(r;xi_points=7,phi_points=3)
    @test projection.xi[1]<=1.31<1.39<=projection.xi[2]
    @test projection.phi==[0.,10.]
    @test all(projection.touches_bounds[2,:])
    z=CR.region_from_moments(zeros(3,3),fill(zeros(3,3),20);
        sample_size=100,subsample_size=20,lower=[0.,0.],upper=[3.,10.])
    @test confidence_test(z,[2.,7.]).accepted
    @test project_region(z;xi_points=3,phi_points=3).retained_cells==trues(2,2)
    @test_throws ArgumentError CR.region_from_moments(W,[W,fill(NaN,2,3)];
        sample_size=100,subsample_size=20)
    @test_throws ArgumentError CR.region_from_moments(W,fill(W,20);
        sample_size=20,subsample_size=20)
end

@testset "candidate-dependent critical values and fixed normalization" begin
    full=[-2. 0. 1.; 0. 0. 0.]
    subs=[[ -Float64(k) 0. 1.; 0. 0. 0.] for k in 1:20]
    r=CR.region_from_moments(full,subs;sample_size=100,subsample_size=20)
    t=confidence_test(r,[1.,0.])
    @test t.statistic==100*4/2
    @test t.critical_value==20*19^2/2
    @test confidence_test(r,[1.,30.]).critical_value==0
    # Grid interval bounds enclose many off-grid evaluations; rejected cells
    # must contain no accepted point in this independent sample of points.
    pr=project_region(r;xi_points=5,phi_points=11)
    rng=MersenneTwister(31)
    for _ in 1:100
        theta=[20*rand(rng),30*rand(rng)]
        ix=clamp(searchsortedlast(pr.xi_grid,theta[1]),1,4)
        ip=clamp(searchsortedlast(pr.phi_grid,theta[2]),1,10)
        @test !confidence_test(r,theta).accepted || pr.retained_cells[ix,ip]
    end
end

@testset "subsample failure is retained and invalidates inference" begin
    cfg=get_params(rlnfirms=2,kmax=3,entry_k=2,numtimes=30)
    data=BBLData(2,30,cfg.wmax,3)
    data.dstate .= [2. 1.];data.dfirmns .= [1. 2.]
    data.dprice .= 4.;data.dquant .= .1
    p=WP.WSimParams(2,3,2,1,2,.9,[0.,0.],zeros(2,cfg.wmax),zeros(2,cfg.wmax),
                    ones(2,cfg.wmax),zeros(cfg.wmax))
    design=InequalityDesign([[2,1]],[1],[0.],[.75])
    calls=Ref(0)
    fit=(sample,c;kwargs...)->begin
        calls[]+=1
        calls[]==4 && error("injected first-stage failure")
        (; inputs=p,metadata=Dict{String,Any}())
    end
    result=payoff_confidence_region(data,cfg,design;subsample_length=10,nsubsamples=20,
                                    fit_fn=fit,verbose=false)
    @test !result.ok && result.region===nothing
    @test calls[]==21
    @test length(result.failures)==1 && haskey(result.failures,3)
    @test length(unique(result.block_starts))==20
    @test data.numtimes==30 && all(data.transition_valid)
    # With 21 possible starts the default uses all 21, not an invalid 199.
    good_fit=(sample,c;kwargs...)->(;inputs=p,metadata=Dict{String,Any}())
    good=payoff_confidence_region(data,cfg,design;subsample_length=10,
        fit_fn=good_fit,verbose=false)
    @test good.ok && length(good.block_starts)==21
    @test_throws ArgumentError payoff_confidence_region(data,cfg,design;
        subsample_length=10,lower=[0.,0.],upper=[-1.,2.],fit_fn=good_fit,verbose=false)
    output=joinpath(mktempdir(;cleanup=false),"saved_region")
    save_confidence_region(output,good;xi_points=4,phi_points=5)
    restored=deserialize(joinpath(output,"confidence_region.jls"))
    @test restored.region.full_moments==good.region.full_moments
    @test confidence_test(restored.region,[1.,6.])==confidence_test(good.region,[1.,6.])
    @test TOML.parsefile(joinpath(output,"summary.toml"))["ok"]
    @test_throws ArgumentError save_confidence_region(output,good)
    data.transition_valid[5]=false
    @test_throws ArgumentError payoff_confidence_region(data,cfg,design;
        subsample_length=10,nsubsamples=20,fit_fn=fit,verbose=false)
end
end
