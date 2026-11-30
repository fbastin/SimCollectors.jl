# File M/M/1 avec collecteurs SimCollectors : julia --project=examples examples/mm1.jl
using ConcurrentSim, ResumableFunctions, RandomDataStreams, SimCollectors
using Distributions: Exponential

@resumable function client(env, serveur, μ, flux_srv, sejour)
    t0 = now(env)
    @yield request(serveur)                       # serveur = monitor(Resource(...))
    @yield timeout(env, rand(flux_srv, Exponential(1 / μ)))
    @yield release(serveur)
    add!(sejour, now(env) - t0)
end

@resumable function source(env, serveur, λ, μ, flux_arr, flux_srv, sejour)
    while true
        @yield timeout(env, rand(flux_arr, Exponential(1 / λ)))
        @process client(env, serveur, μ, flux_srv, sejour)
    end
end

@resumable function rechauffement(env, serveur, sejour, duree)
    @yield timeout(env, duree)
    init!(serveur); reset!(sejour)                # on oublie la période transitoire
end

function replication(λ, μ, horizon, duree_rechauffement, flux_arr, flux_srv)
    sim = Simulation()
    serveur = monitor(Resource(sim, 1); name = "serveur")
    sejour = Tally("séjour")
    @process source(sim, serveur, λ, μ, flux_arr, flux_srv, sejour)
    @process rechauffement(sim, serveur, sejour, duree_rechauffement)
    run(sim, horizon)
    return serveur, sejour
end

λ, μ, R = 0.8, 1.0, 20
gen = MRG32k3aGen(2027)
flux_arr, flux_srv = next_stream!(gen), next_stream!(gen)  # un flux par source d'aléa

# Une réplication : rapport détaillé
serveur, sejour = replication(λ, μ, 25_000.0, 5_000.0, flux_arr, flux_srv)
println("Une réplication :")
report([serveur.busy, serveur.queue, serveur.wait, sejour])

# R réplications indépendantes (un sous-flux chacune) : IC sur les moyennes
Lq, Wq, W, U = Tally("Lq"), Tally("Wq"), Tally("W"), Tally("utilisation")
for r in 1:R
    next_substream!(flux_arr); next_substream!(flux_srv)
    s, so = replication(λ, μ, 25_000.0, 5_000.0, flux_arr, flux_srv)
    add!(Lq, timeaverage(s.queue)); add!(Wq, mean(s.wait))
    add!(W, mean(so)); add!(U, utilization(s))
end
ρ = λ / μ
println("\n$R réplications (théorie : Lq = $(ρ^2/(1-ρ)), Wq = $(ρ/(μ-λ)), W = $(1/(μ-λ)), ρ = $ρ) :")
report([Lq, Wq, W, U])
