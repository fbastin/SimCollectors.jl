using SimCollectors
using Test
using Random, Statistics
using ConcurrentSim, ResumableFunctions, RandomDataStreams
using Distributions: Exponential, TDist, quantile

@testset "SimCollectors" begin

@testset "Tally" begin
    t = Tally("x")
    @test nobs(t) == 0 && isnan(mean(t)) && isnan(var(t)) && isnan(halfwidth(t))
    xs = randn(Xoshiro(1), 1000) .* 3 .+ 10
    foreach(x -> add!(t, x), xs)
    @test nobs(t) == 1000
    @test mean(t) ≈ mean(xs)
    @test var(t) ≈ var(xs)
    @test std(t) ≈ std(xs)
    @test minimum(t) == minimum(xs) && maximum(t) == maximum(xs)
    @test sum(t) ≈ sum(xs)
    lo, hi = confint(t; level = 0.9)
    h = quantile(TDist(999), 0.95) * std(xs) / sqrt(1000)
    @test lo ≈ mean(xs) - h && hi ≈ mean(xs) + h
    @test halfwidth(t; method = :normal) < halfwidth(t)
    @test_throws ArgumentError halfwidth(t; level = 1.5)

    # Welford stays accurate where the one-pass formula fails
    big = Tally()
    for x in (1e9 + 4, 1e9 + 7, 1e9 + 13, 1e9 + 16)
        add!(big, x)
    end
    @test var(big) ≈ 30.0

    reset!(t)
    @test nobs(t) == 0 && isnan(mean(t))
end

@testset "merge!" begin
    xs = rand(Xoshiro(2), 501)
    a, b, all_ = Tally(), Tally(), Tally()
    foreach(x -> add!(a, x), xs[1:200])
    foreach(x -> add!(b, x), xs[201:end])
    foreach(x -> add!(all_, x), xs)
    merge!(a, b)
    @test nobs(a) == nobs(all_)
    @test mean(a) ≈ mean(all_) && var(a) ≈ var(all_)
    @test minimum(a) == minimum(all_) && maximum(a) == maximum(all_)
    e = Tally(); merge!(e, all_)
    @test mean(e) ≈ mean(all_) && var(e) ≈ var(all_)
end

@testset "TallyStore and batch means" begin
    ts = TallyStore("y")
    xs = collect(1.0:100.0)
    foreach(x -> add!(ts, x), xs)
    @test observations(ts) == xs
    @test mean(ts) ≈ 50.5 && var(ts) ≈ var(xs)
    @test quantile(ts, 0.5) ≈ median(xs)
    bm = batchmeans(ts, 4)                   # batches 1:25, 26:50, ...
    @test nobs(bm) == 4
    @test mean(bm) ≈ 50.5
    @test var(bm) ≈ var([13.0, 38.0, 63.0, 88.0])
    @test nobs(batchmeans(TallyStore("z") |> s -> (foreach(x -> add!(s, x), 1:10); s), 3)) == 3
    @test_throws ArgumentError batchmeans(ts, 1)
    reset!(ts)
    @test isempty(observations(ts)) && nobs(ts) == 0
end

@testset "Accumulate (explicit times)" begin
    # X = 0 on [0,2), 3 on [2,5), 1 on [5,10]
    a = Accumulate("q")
    update!(a, 2.0, 3)
    update!(a, 5.0, 1)
    @test integral(a, 10.0) ≈ 3 * 3 + 1 * 5
    @test timeaverage(a, 10.0) ≈ 14 / 10
    @test timeaverage(a) ≈ 9 / 5             # up to the last update
    @test minimum(a) == 0 && maximum(a) == 3
    # several updates at the same time: only the last one counts
    update!(a, 5.0, 7); update!(a, 5.0, 1)
    @test timeaverage(a, 10.0) ≈ 14 / 10
    @test_throws ArgumentError update!(a, 4.0, 1)
    @test_throws ArgumentError update!(a, 1)  # no clock
    # warm-up truncation
    init!(a, 6.0)
    update!(a, 8.0, 4)
    @test timeaverage(a, 10.0) ≈ (1 * 2 + 4 * 2) / 4
end

@testset "report" begin
    t = Tally("attente"); foreach(x -> add!(t, x), 1:10)
    a = Accumulate("file"); update!(a, 1.0, 2); update!(a, 3.0, 0)
    out = sprint(io -> report(io, [t, a]))
    @test occursin("attente", out) && occursin("file", out) && occursin("±95%", out)
    @test occursin("5.5", out)
end

# ---------------------------------------------------------------------------
# ConcurrentSim extension
# ---------------------------------------------------------------------------

@resumable function client(env, m, μ, rng, sojourn)
    t0 = now(env)
    @yield request(m)
    @yield timeout(env, rand(rng, Exponential(1 / μ)))
    @yield release(m)
    add!(sojourn, now(env) - t0)
end

@resumable function source(env, m, λ, μ, rng_arr, rng_srv, sojourn)
    while true
        @yield timeout(env, rand(rng_arr, Exponential(1 / λ)))
        @process client(env, m, μ, rng_srv, sojourn)
    end
end

@resumable function warmup(env, m, sojourn, tw)
    @yield timeout(env, tw)
    init!(m); reset!(sojourn)
end

function mm1(λ, μ, T, tw, rng_arr, rng_srv; c = 1)
    sim = Simulation()
    m = monitor(Resource(sim, c); name = "serveur")
    sojourn = Tally("séjour")
    @process source(sim, m, λ, μ, rng_arr, rng_srv, sojourn)
    @process warmup(sim, m, sojourn, tw)
    run(sim, T)
    return m, sojourn, sim
end

@testset "Accumulate bound to the clock" begin
    sim = Simulation()
    a = Accumulate(sim, "niveau", 2)
    @resumable function p(env, a)
        @yield timeout(env, 3.0); update!(a, 5)
        @yield timeout(env, 1.0); update!(a, 0)
    end
    @process p(sim, a)
    run(sim, 10.0)
    @test timeaverage(a) ≈ (2 * 3 + 5 * 1) / 10
    @test integral(a) ≈ 11
end

@testset "monitor: exact bookkeeping" begin
    # deterministic: 3 jobs at t = 0 on 2 servers, durations 3, 5, 1
    sim = Simulation()
    m = monitor(Resource(sim, 2))
    @resumable function job(env, m, d)
        @yield request(m); @yield timeout(env, d); @yield release(m)
    end
    for d in (3.0, 5.0, 1.0); @process job(sim, m, d); end
    run(sim, 10.0)
    # busy: 2 on [0,5) except job 3 runs [3,4) -> 2 on [0,4), 1 on [4,5), 0 after
    @test integral(m.busy) ≈ 2 * 4 + 1 * 1
    @test integral(m.queue) ≈ 3.0             # job 3 waits [0,3)
    @test nobs(m.wait) == 3 && sum(m.wait) ≈ 3.0
    @test utilization(m) ≈ 9 / 20
end

@testset "monitor: cancel (reneging)" begin
    sim = Simulation()
    m = monitor(Resource(sim, 1))
    served = Ref(0); gave_up = Ref(0)
    @resumable function impatient(env, m, patience, served, gave_up)
        req = request(m)
        @yield req | timeout(env, patience)
        if state(req) == ConcurrentSim.idle
            cancel(m, req); gave_up[] += 1
        else
            @yield timeout(env, 3.0); @yield release(m); served[] += 1
        end
    end
    @resumable function arrivals(env, m, served, gave_up)
        for _ in 1:10
            @process impatient(env, m, 2.0, served, gave_up)
            @yield timeout(env, 1.0)
        end
    end
    @process arrivals(sim, m, served, gave_up)
    run(sim)
    @test served[] == 4 && gave_up[] == 6
    @test nobs(m.wait) == 4
    @test m.queue.xlast == 0 && m.busy.xlast == 0
end

@testset "monitor: M/M/1 against theory (ρ = 0.8)" begin
    λ, μ = 0.8, 1.0
    ρ = λ / μ
    L, Lq, W, Wq = ρ / (1 - ρ), ρ^2 / (1 - ρ), 1 / (μ - λ), ρ / (μ - λ)
    gen = MRG32k3aGen(12345)
    fa, fs = next_stream!(gen), next_stream!(gen)
    R = 20
    util, q, wq, w = Tally(), Tally(), Tally(), Tally()
    for r in 1:R
        m, sojourn, sim = mm1(λ, μ, 25_000.0, 5_000.0, fa, fs)
        add!(util, utilization(m)); add!(q, timeaverage(m.queue))
        add!(wq, mean(m.wait)); add!(w, mean(sojourn))
        # Little's law within one run, on the truncated window
        @test timeaverage(m.queue) ≈ (nobs(m.wait) / 20_000) * mean(m.wait) rtol = 0.05
        next_substream!(fa); next_substream!(fs)
    end
    for (tally, exact) in ((util, ρ), (q, Lq), (wq, Wq), (w, W))
        lo, hi = confint(tally; level = 0.99)
        @test lo ≤ exact ≤ hi
    end
    report(devnull, [util, q, wq, w])
end

@testset "monitor: M/M/c with c = 3" begin
    λ, μ, c = 2.4, 1.0, 3
    a = λ / μ; ρ = a / c
    p0 = inv(sum(a^k / factorial(k) for k in 0:c-1) + a^c / (factorial(c) * (1 - ρ)))
    Lq = p0 * a^c * ρ / (factorial(c) * (1 - ρ)^2)
    gen = MRG32k3aGen(777)
    fa, fs = next_stream!(gen), next_stream!(gen)
    q, util = Tally(), Tally()
    for r in 1:20
        m, _, _ = mm1(λ, μ, 25_000.0, 5_000.0, fa, fs; c)
        add!(q, timeaverage(m.queue)); add!(util, utilization(m))
        next_substream!(fa); next_substream!(fs)
    end
    lo, hi = confint(q; level = 0.99)
    @test lo ≤ Lq ≤ hi
    lo, hi = confint(util; level = 0.99)
    @test lo ≤ ρ ≤ hi
end

end
