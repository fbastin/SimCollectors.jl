module SimCollectorsConcurrentSimExt

using SimCollectors
using SimCollectors: Accumulate, Tally, StatProbe
import SimCollectors: _now, monitor, utilization, init!, reset!, report
using ConcurrentSim
using ConcurrentSim: Environment, Resource, append_callback

_now(env::Environment) = Float64(now(env))

"""
    Accumulate(env::Environment, name = "", x0 = 0.0)

`Accumulate` bound to the clock of `env`: `update!(a, x)` records `x` at
`now(env)`, and `timeaverage(a)` integrates up to `now(env)`.
"""
SimCollectors.Accumulate(env::Environment, name::AbstractString = "", x0::Real = 0.0) =
    SimCollectors._accumulate_on_clock(env, name, x0)

"""
    MonitoredResource

Returned by [`monitor`](@ref). Use `request`, `release` and `cancel` on it
exactly as on the wrapped `Resource` (field `res`).
"""
struct MonitoredResource{E<:Environment}
    res::Resource
    env::E
    busy::Accumulate{E}
    queue::Accumulate{E}
    wait::Tally
end

function monitor(res::Resource; name::AbstractString = "resource")
    env = res.env
    return MonitoredResource(res, env,
                             Accumulate(env, name * ": busy", res.level),
                             Accumulate(env, name * ": queue", length(res.put_queue)),
                             Tally(name * ": wait"))
end

# Several records at the same instant are harmless: the intermediate values
# last zero time and do not change the integrals.
function _record!(m::MonitoredResource)
    update!(m.busy, m.res.level)
    update!(m.queue, length(m.res.put_queue))
    return nothing
end

function ConcurrentSim.request(m::MonitoredResource; priority::Number = 0)
    t0 = now(m.env)
    req = request(m.res; priority)
    _record!(m)                      # the request joins the queue, or is granted at once
    append_callback(req) do ev       # runs when the request is granted
        add!(m.wait, now(m.env) - t0)
        _record!(m)
    end
    return req
end

function ConcurrentSim.release(m::MonitoredResource; priority::Number = 0)
    ev = release(m.res; priority)
    _record!(m)                      # the release may grant a waiting request at once
    append_callback(_ -> _record!(m), ev)
    return ev
end

function ConcurrentSim.cancel(m::MonitoredResource, req)
    out = cancel(m.res, req)
    _record!(m)
    return out
end

utilization(m::MonitoredResource) = timeaverage(m.busy) / m.res.capacity

"""
    init!(m::MonitoredResource)

Restarts the observation window at the current time (end of warm-up): the
time averages restart from `now(env)` and the waiting-time tally is emptied.
"""
function init!(m::MonitoredResource)
    init!(m.busy); init!(m.queue); reset!(m.wait)
    return m
end

reset!(m::MonitoredResource) = init!(m)

report(io::IO, m::MonitoredResource; kw...) = report(io, StatProbe[m.busy, m.queue, m.wait]; kw...)
report(m::MonitoredResource; kw...) = report(stdout, m; kw...)

function Base.show(io::IO, m::MonitoredResource)
    print(io, "MonitoredResource(capacity = ", m.res.capacity, ", level = ", m.res.level,
          ", waiting = ", length(m.res.put_queue), ")")
end

end # module
