"""
    SimCollectors

Statistical collectors for stochastic simulation, in the spirit of the
`Tally`, `TallyStore` and `Accumulate` classes of SSJ
(<https://github.com/umontreal-simul/ssj>).

- [`Tally`](@ref): observation-based statistics (Welford), confidence intervals.
- [`TallyStore`](@ref): a `Tally` that also keeps the observations (quantiles, batch means).
- [`Accumulate`](@ref): time-weighted statistics of a piecewise-constant process.

The core has no dependency on any simulation engine. Loading `ConcurrentSim`
activates an extension that binds an `Accumulate` to the simulation clock and
provides [`monitor`](@ref) for resources.
"""
module SimCollectors

using Printf
using Statistics
using Distributions: TDist, Normal, quantile

export StatProbe, Tally, TallyStore, Accumulate
export add!, update!, init!, reset!, nobs, confint, halfwidth
export timeaverage, integral, observations, batchmeans, report
export monitor, utilization
export mean, var, std, quantile

# ---------------------------------------------------------------------------
# Common interface
# ---------------------------------------------------------------------------

"""
    StatProbe

Abstract supertype of all collectors. Every probe has a `name` field.
"""
abstract type StatProbe end

name(p::StatProbe) = p.name

# ---------------------------------------------------------------------------
# Tally
# ---------------------------------------------------------------------------

"""
    Tally(name = "")

Collects scalar observations `x₁, x₂, …` and maintains, in O(1) memory and
time per observation, their number, mean, variance (Welford's algorithm),
minimum, maximum and sum. Observations are not stored (see [`TallyStore`](@ref)).

```julia
t = Tally("Waiting time")
add!(t, 2.3); add!(t, 1.1)
mean(t), var(t), confint(t)
```
"""
mutable struct Tally <: StatProbe
    name::String
    n::Int
    mean::Float64
    m2::Float64          # sum of squared deviations from the running mean
    min::Float64
    max::Float64
end

Tally(name::AbstractString = "") = Tally(String(name), 0, 0.0, 0.0, Inf, -Inf)

"""
    add!(t::Tally, x)

Adds the observation `x` to `t`.
"""
function add!(t::Tally, x::Real)
    xf = Float64(x)
    t.n += 1
    δ = xf - t.mean
    t.mean += δ / t.n
    t.m2 += δ * (xf - t.mean)
    xf < t.min && (t.min = xf)
    xf > t.max && (t.max = xf)
    return t
end

"""
    reset!(probe)

Erases every observation collected so far.
"""
function reset!(t::Tally)
    t.n = 0; t.mean = 0.0; t.m2 = 0.0; t.min = Inf; t.max = -Inf
    return t
end

"""
    nobs(t)

Number of observations collected.
"""
nobs(t::Tally) = t.n

Statistics.mean(t::Tally) = t.n == 0 ? NaN : t.mean
Statistics.var(t::Tally) = t.n < 2 ? NaN : t.m2 / (t.n - 1)
Statistics.std(t::Tally) = sqrt(var(t))
Base.minimum(t::Tally) = t.n == 0 ? NaN : t.min
Base.maximum(t::Tally) = t.n == 0 ? NaN : t.max
Base.sum(t::Tally) = t.n * t.mean

"""
    merge!(a::Tally, b::Tally)

Merges the observations of `b` into `a`, as if they had all been added to `a`
(parallel formula of Chan, Golub and LeVeque). Use it to combine tallies
filled by independent replications or threads.
"""
function Base.merge!(a::Tally, b::Tally)
    b.n == 0 && return a
    if a.n == 0
        a.n, a.mean, a.m2, a.min, a.max = b.n, b.mean, b.m2, b.min, b.max
        return a
    end
    n = a.n + b.n
    δ = b.mean - a.mean
    a.mean += δ * b.n / n
    a.m2 += b.m2 + δ^2 * a.n * b.n / n
    a.n = n
    a.min = min(a.min, b.min)
    a.max = max(a.max, b.max)
    return a
end

function _critical(level::Real, n::Integer, method::Symbol)
    0 < level < 1 || throw(ArgumentError("level must be in (0, 1)"))
    p = 1 - (1 - level) / 2
    method === :student && return quantile(TDist(n - 1), p)
    method === :normal && return quantile(Normal(), p)
    throw(ArgumentError("method must be :student or :normal"))
end

"""
    halfwidth(t; level = 0.95, method = :student)

Half-width of the confidence interval on the mean, `c · s / √n`, where `c` is
the Student (`method = :student`, default) or normal (`:normal`) quantile.
Returns `NaN` with fewer than two observations.
"""
function halfwidth(t::Tally; level::Real = 0.95, method::Symbol = :student)
    t.n < 2 && return NaN
    return _critical(level, t.n, method) * std(t) / sqrt(t.n)
end

"""
    confint(t; level = 0.95, method = :student) -> (lower, upper)

Confidence interval on the mean of the observations, which assumes they are
i.i.d. (for instance one value per independent replication).
"""
function confint(t::Tally; level::Real = 0.95, method::Symbol = :student)
    h = halfwidth(t; level, method)
    return (mean(t) - h, mean(t) + h)
end

function Base.show(io::IO, t::Tally)
    print(io, "Tally(\"", t.name, "\", n = ", t.n)
    t.n > 0 && @printf(io, ", mean = %.6g", mean(t))
    t.n > 1 && @printf(io, ", std = %.6g", std(t))
    print(io, ")")
end

# ---------------------------------------------------------------------------
# TallyStore
# ---------------------------------------------------------------------------

"""
    TallyStore(name = "")

A [`Tally`](@ref) that also stores every observation, in order. Gives access
to quantiles, to the raw data ([`observations`](@ref)) and to batch means
([`batchmeans`](@ref)), at the cost of O(n) memory.
"""
struct TallyStore <: StatProbe
    name::String
    tally::Tally
    obs::Vector{Float64}
end

TallyStore(name::AbstractString = "") = TallyStore(String(name), Tally(name), Float64[])

function add!(ts::TallyStore, x::Real)
    add!(ts.tally, x)
    push!(ts.obs, Float64(x))
    return ts
end

reset!(ts::TallyStore) = (reset!(ts.tally); empty!(ts.obs); ts)

"""
    observations(ts::TallyStore)

The vector of stored observations (not a copy: do not modify it).
"""
observations(ts::TallyStore) = ts.obs

nobs(ts::TallyStore) = nobs(ts.tally)
Statistics.mean(ts::TallyStore) = mean(ts.tally)
Statistics.var(ts::TallyStore) = var(ts.tally)
Statistics.std(ts::TallyStore) = std(ts.tally)
Base.minimum(ts::TallyStore) = minimum(ts.tally)
Base.maximum(ts::TallyStore) = maximum(ts.tally)
Base.sum(ts::TallyStore) = sum(ts.tally)
halfwidth(ts::TallyStore; kw...) = halfwidth(ts.tally; kw...)
confint(ts::TallyStore; kw...) = confint(ts.tally; kw...)

"""
    quantile(ts::TallyStore, p)

Empirical quantile(s) of the stored observations.
"""
Statistics.quantile(ts::TallyStore, p) = quantile(ts.obs, p)

function Base.merge!(a::TallyStore, b::TallyStore)
    merge!(a.tally, b.tally)
    append!(a.obs, b.obs)
    return a
end

"""
    batchmeans(ts::TallyStore, k; name = ts.name * " (batch means)") -> Tally

Splits the stored observations into `k` consecutive batches of equal size
`b = n ÷ k` and returns a `Tally` of the `k` batch means. The last `n - k·b`
observations are ignored. Apply [`confint`](@ref) to the result to get the
batch-means confidence interval for a steady-state mean (remove the warm-up
period first).
"""
function batchmeans(ts::TallyStore, k::Integer; name::AbstractString = ts.name * " (batch means)")
    n = length(ts.obs)
    k ≥ 2 || throw(ArgumentError("k must be at least 2"))
    b = n ÷ k
    b ≥ 1 || throw(ArgumentError("not enough observations for $k batches"))
    t = Tally(name)
    for j in 1:k
        add!(t, mean(@view ts.obs[(j - 1) * b + 1:j * b]))
    end
    return t
end

Base.show(io::IO, ts::TallyStore) =
    print(io, "TallyStore(\"", ts.name, "\", n = ", nobs(ts), ")")

# ---------------------------------------------------------------------------
# Accumulate
# ---------------------------------------------------------------------------

"""
    Accumulate(name = "", x0 = 0.0; t0 = 0.0)

Time-weighted statistics of a piecewise-constant process `X(t)` (number in
queue, number of busy servers, inventory level…). Call
`update!(a, t, x)` every time the process jumps to the value `x` at time `t`;
[`timeaverage`](@ref) then returns

    (1 / (t - t₀)) ∫_{t₀}^{t} X(s) ds.

With `ConcurrentSim` loaded, `Accumulate(env, name)` binds the collector to
the simulation clock and `update!(a, x)` uses `now(env)`.
"""
mutable struct Accumulate{C} <: StatProbe
    name::String
    clock::C             # `nothing`, or an object understood by `_now`
    t0::Float64          # start of the observation window
    tlast::Float64       # time of the last update
    xlast::Float64       # current value of the process
    area::Float64        # ∫_{t0}^{tlast} X(s) ds
    min::Float64
    max::Float64
end

function Accumulate(name::AbstractString = "", x0::Real = 0.0; t0::Real = 0.0)
    return Accumulate{Nothing}(String(name), nothing, Float64(t0), Float64(t0),
                               Float64(x0), 0.0, Float64(x0), Float64(x0))
end

function _accumulate_on_clock(clock, name::AbstractString, x0::Real)
    t = _now(clock)
    return Accumulate{typeof(clock)}(String(name), clock, t, t, Float64(x0), 0.0,
                                     Float64(x0), Float64(x0))
end

"""
    _now(clock)

Current time of a clock. Extensions add methods for simulation environments.
"""
_now(::Nothing) = throw(ArgumentError(
    "this Accumulate has no clock: call update!(a, t, x) with an explicit time"))

"""
    update!(a::Accumulate, t, x)
    update!(a::Accumulate, x)        # clock-bound collector

Records that the process takes the value `x` from time `t` on. Times must be
non-decreasing. Several updates at the same time are allowed; only the last
one counts, since the earlier values last zero time.
"""
function update!(a::Accumulate, t::Real, x::Real)
    tf = Float64(t)
    tf < a.tlast && throw(ArgumentError("time goes backwards: $tf < $(a.tlast)"))
    a.area += a.xlast * (tf - a.tlast)
    a.tlast = tf
    a.xlast = Float64(x)
    a.xlast < a.min && (a.min = a.xlast)
    a.xlast > a.max && (a.max = a.xlast)
    return a
end

update!(a::Accumulate, x::Real) = update!(a, _now(a.clock), x)

"""
    init!(a::Accumulate, t, x = current value)
    init!(a::Accumulate)              # clock-bound collector: t = now

Restarts the observation window at time `t`, keeping the current value of the
process (or setting it to `x`). Use it at the end of the warm-up period.
"""
function init!(a::Accumulate, t::Real, x::Real = a.xlast)
    tf = Float64(t)
    a.t0 = tf; a.tlast = tf; a.xlast = Float64(x)
    a.area = 0.0; a.min = a.xlast; a.max = a.xlast
    return a
end

init!(a::Accumulate) = init!(a, _now(a.clock))

reset!(a::Accumulate) = a.clock === nothing ? init!(a, a.t0, 0.0) : init!(a, _now(a.clock), 0.0)

_default_time(a::Accumulate{Nothing}) = a.tlast
_default_time(a::Accumulate) = _now(a.clock)

"""
    integral(a::Accumulate, t = now)

`∫_{t₀}^{t} X(s) ds`, extending the current value up to `t`.
"""
function integral(a::Accumulate, t::Real = _default_time(a))
    t < a.tlast && throw(ArgumentError("t = $t is before the last update ($(a.tlast))"))
    return a.area + a.xlast * (t - a.tlast)
end

"""
    timeaverage(a::Accumulate, t = now)

Time average of the process over `[t₀, t]`. Without a clock, `t` defaults to
the time of the last update.
"""
function timeaverage(a::Accumulate, t::Real = _default_time(a))
    t == a.t0 && return NaN
    return integral(a, t) / (t - a.t0)
end

Statistics.mean(a::Accumulate) = timeaverage(a)
Base.minimum(a::Accumulate) = a.min
Base.maximum(a::Accumulate) = a.max

function Base.show(io::IO, a::Accumulate)
    print(io, "Accumulate(\"", a.name, "\"")
    @printf(io, ", window = [%.6g, %.6g]", a.t0, _default_time(a))
    m = timeaverage(a)
    isnan(m) || @printf(io, ", time average = %.6g", m)
    print(io, ")")
end

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

_fmt(x) = isnan(x) ? "—" : @sprintf("%.5g", x)

"""
    report([io,] probes; level = 0.95)

Prints a table summarising the collectors: number of observations, mean,
standard deviation, minimum, maximum and confidence-interval half-width.
For an `Accumulate`, the mean is the time average and the columns that make
no sense for a continuous-time process show `—`.
"""
function report(io::IO, probes; level::Real = 0.95)
    rows = map(probes) do p
        if p isa Accumulate
            (name(p), "—", _fmt(timeaverage(p)), "—", _fmt(minimum(p)), _fmt(maximum(p)), "—")
        else
            (name(p), string(nobs(p)), _fmt(mean(p)), _fmt(std(p)), _fmt(minimum(p)),
             _fmt(maximum(p)), _fmt(halfwidth(p; level)))
        end
    end
    header = ("Collector", "n", "mean", "std", "min", "max",
              @sprintf("±%g%%", 100 * level))
    widths = [maximum(length, (header[j], (r[j] for r in rows)...)) for j in 1:7]
    line(cells) = join((j == 1 ? rpad(c, widths[j]) : lpad(c, widths[j]) for (j, c) in enumerate(cells)), "  ")
    println(io, line(header))
    println(io, join(("-"^w for w in widths), "  "))
    foreach(r -> println(io, line(r)), rows)
    return nothing
end

report(probes; kw...) = report(stdout, probes; kw...)
report(io::IO, p::StatProbe; kw...) = report(io, [p]; kw...)
report(p::StatProbe; kw...) = report(stdout, [p]; kw...)

# ---------------------------------------------------------------------------
# Functions given methods by the simulation-engine extensions
# ---------------------------------------------------------------------------

"""
    monitor(res; name = "resource")

Wraps a ConcurrentSim `Resource` so that every `request`, `release` and
`cancel` made through the wrapper updates three collectors:

- `m.busy`: `Accumulate` of the number of busy units (`res.level`);
- `m.queue`: `Accumulate` of the number of waiting requests;
- `m.wait`: `Tally` of the waiting times of granted requests.

Requires `using ConcurrentSim`.
"""
function monitor end

"""
    utilization(m)

Time-average fraction of busy capacity of a monitored resource.
"""
function utilization end

end # module
