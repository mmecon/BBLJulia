module GaussBlockTests
using Test, BBLJulia, LinearAlgebra, Random, Statistics
const BS=BBLJulia.BBLStateSpace
const LL=BBLJulia.LLReg
const BP=BBLJulia.BertrandProfitProc
const GM=BBLJulia.GmOpt
const EP=BBLJulia.EstEntryProc
const WP=BBLJulia.WProc

@testset "GAUSS encoding formula on the complete reference grid" begin
    table=BS.gen_binom_matrix(3,20)
    states=[[a,b,c] for a in 0:20 for b in 0:a for c in 0:b]
    @test length(states)==1771
    @test all(BS.encode(s,table,3)==i for (i,s) in enumerate(states))
    @test all(BS.decode(i,table,3)==s for (i,s) in enumerate(states))
    @test all(1+sum(binomial(s[j]+3-j,4-j) for j in 1:3)==i
              for (i,s) in enumerate(states))
    compact=[[a,b] for a in 0:20 for b in 0:a]
    @test all(BS.decode2(i,table,3)==s for (i,s) in enumerate(compact))
end

@testset "GAUSS llreg2 and missing wllreg counterpart" begin
    X=[0. 1 3 4 6; 1. 3 2 5 0]
    y=[.1,.4,.3,1.2,.8]
    x0=[2.,2.5]; bw=[2.,3.]
    kernel=exp.(-.5 .* vec(sum(((X .- x0) ./ bw) .^ 2;dims=1)))
    Z=hcat(ones(5),X')
    for obsweights in (ones(5),[1.,2.,0.,4.,.5])
        weights=kernel .* obsweights
        reference=dot([1.;x0],(Z'*Diagonal(weights)*Z)\(Z'*(weights .* y)))
        @test LL.wllreg(x0,bw,X,y,obsweights) ≈ reference atol=1e-12
    end
    @test LL.llreg(x0,bw,X,y) ≈ LL.wllreg(x0,bw,X,y,ones(5)) atol=1e-14
    @test LL.wllreg([1.],1.,ones(1,3),[1.,3.,7.],[1.,2.,0.]) ≈ 7/3
    @test_throws ArgumentError LL.wllreg(x0,bw,X,y,zeros(5))
    @test_throws ArgumentError LL.wllreg(x0,bw,X,y,[-1.,1.,1.,1.,1.])
    @test_throws DimensionMismatch LL.wllreg(x0,bw,X,y,ones(4))
end

@testset "GAUSS normalized Bertrand FOC at very small shares" begin
    cfg=get_params()
    p=ModelParams(1,1,cfg.M,[3.],6.,1.5,.1,5.,1.5,-25.)
    price,share,_=BP.solve_market([-60.],p)
    @test 0 < only(share) < 1e-40
    @test only(price) ≈ (6+1.5*3)/2.5 atol=1e-8
    @test abs(1-(only(price)-3)*1.5/(6-only(price))*(1-only(share))) < 1e-8
    p3=ModelParams(3,1,cfg.M,fill(3.,3),6.,1.5,.1,5.,1.5,-25.)
    for state in ([20,15,7],[7,3,0],[1,0,0])
        quality=1.5 .* state .- 25
        price,share,profit=BP.solve_market(quality,p3)
        numer=exp.(.1 .* (5  .-  (5  .-  quality) .^ 4  ./ 25^3)) .* (6  .- price) .^ 1.5
        @test share ≈ numer ./ (1+sum(numer)) atol=1e-14
        @test maximum(abs.(1  .- (price .- 3) .* 1.5 ./ (6  .- price) .* (1  .- share))) < 1e-8
        @test profit ≈ 5  .*  (price .- 3) .* share atol=1e-14
    end
end

@testset "GAUSS invlik shared-shock branches and wmd signs" begin
    a,delta=1.25,.7
    raw=[log(a),log(delta/(1-delta))]
    for changes in ([0,0,0],[-1,0,-1],[1,0,1],[-1,1,0])
        inv=[.2,.8,1.1]
        data=hcat(changes,inv,[5.,6.,7.])
        p=a .* inv ./ (1  .+  a .* inv)
        probability=(1-delta)*prod(changes[j]==1 ? p[j] : changes[j]==0 ? 1-p[j] : 0. for j in 1:3)+
                    delta*prod(changes[j]==0 ? p[j] : changes[j]==-1 ? 1-p[j] : 0. for j in 1:3)
        value,groups,rows=GM._joint_neg_log_likelihood(raw,data,[collect(1:3)],20)
        @test value ≈ -log(max(probability,eps(Float64))) atol=1e-14
        @test (groups,rows)==(1,3)
    end
    W=[1. 2 3; -2. 1 -.1; 0 0 0]
    b=[-1.,6.]
    @test WP.wmd_objective(b,W)==sum(t<0 ? t^2 : 0. for t in W*[1.;b])
end

# Matrix-style transcription of estentry.prg:50-159. This deliberately keeps
# individual exits and original future-entry indexing, unlike the C W routine.
function gauss_edventry(state,theta,p,binom,investdraws,outsidedraws,entrydraws)
    totals=zeros(p.nentrysim)
    for s in 1:p.nentrysim
        current=copy(state); me=p.rlnfirms
        for t in 1:p.nper
            me<0 && break
            row=(s-1)*p.nper+t
            w=BS.encode(current,binom,p.rlnfirms)
            x=max.(p.predinvest[:,w],0)
            og=outsidedraws[row]<p.invparams[2]
            next=(current .+ (investdraws[row,:] .< p.invparams[1] .* x ./ (1  .+ p.invparams[1] .* x)) .- og) .* (current.>0)
            next=min.(next,p.kmax)
            next=next .* (next.>=1) .+ (next .< 1) .* (current.>0)
            if t>1
                next  .*= p.predexit[:,w]  .<= .5
                if p.predexit[me,w]>.5
                    me=-1; totals[s]+=theta[2]*p.betad^(t-1)
                else
                    totals[s]+=(p.newprofit[me,w]+theta[1]*x[me])*p.betad^(t-1)
                end
            else
                next[1:end-1]  .*= p.predexit[1:end-1,w]  .<= .5
            end
            if t>1 && next[end]==0
                current[end]=0
                if entrydraws[row]<p.entryllrg[BS.encode(current,binom,p.rlnfirms)]
                    next[end]=p.entry_k-og
                end
            end
            t==1 && (next[end]=p.entry_k-og)
            if me>0
                perm=sortperm(next;rev=true,alg=Base.Sort.MergeSort)
                current=next[perm]; me=findfirst(==(me),perm)
            end
        end
    end
    return mean(totals)
end

@testset "GAUSS entry value simulation with identical draws" begin
    cfg=get_params(rlnfirms=3,kmax=4,entry_k=2,nentrysim=20,nper=8)
    binom=BS.gen_binom_matrix(3,4); rng=MersenneTwister(773)
    x=rand(rng,3,cfg.wmax); ex=2  .* rand(rng,3,cfg.wmax) .- 1
    profit=rand(rng,3,cfg.wmax); entry=rand(rng,cfg.wmax)
    p=EntryParams(3,cfg.wmax2,20,8,4,2,.925,ones(cfg.wmax2),entry,x,ex,profit,[1.25,.7])
    for _ in 1:30
        state=vcat(sort(rand(rng,0:4,2);rev=true),0)
        inv=rand(rng,160,3); og=rand(rng,160); ent=rand(rng,160)
        ref=gauss_edventry(state,[-1.,6.],p,binom,inv,og,ent)
        actual=EP.edventry(state,3,[1.,6.],p,binom,inv,og,ent,zeros(Int,3),zeros(Int,3))
        @test actual ≈ ref atol=1e-12
    end
end
end
