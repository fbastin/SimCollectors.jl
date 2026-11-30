# SimCollectors.jl

Collecteurs statistiques pour la simulation stochastique en Julia, inspirés des
classes `Tally`, `TallyStore` et `Accumulate` de
[SSJ](https://github.com/umontreal-simul/ssj), avec une intégration optionnelle
à [ConcurrentSim.jl](https://github.com/JuliaDynamics/ConcurrentSim.jl).

*Statistical collectors for stochastic simulation (SSJ-style `Tally`,
`TallyStore`, `Accumulate`), with an optional ConcurrentSim.jl extension.*

## Collecteurs

| Type | Rôle |
|---|---|
| `Tally` | Observations ponctuelles (temps d'attente, coûts…) : effectif, moyenne, variance (Welford), min, max, intervalle de confiance. Mémoire O(1), aucune allocation. |
| `TallyStore` | `Tally` qui conserve les observations : quantiles, données brutes, moyennes par lots. |
| `Accumulate` | Moyenne temporelle d'un processus constant par morceaux (longueur de file, serveurs occupés, stock). |

```julia
using SimCollectors

t = Tally("attente")
add!(t, 2.3); add!(t, 1.1); add!(t, 4.0)
mean(t), std(t), confint(t; level = 0.95)

a = Accumulate("file")            # X(t) = 0 au départ
update!(a, 2.0, 3)                # X passe à 3 au temps 2
update!(a, 5.0, 1)
timeaverage(a, 10.0)              # (1/10) ∫₀¹⁰ X(s) ds = 1.4

merge!(t1, t2)                    # fusion exacte (réplications en parallèle)
init!(a, t_w)                     # nouvelle fenêtre à la fin du réchauffement
batchmeans(ts, 20)                # Tally des 20 moyennes par lots d'un TallyStore
report([t, a])                    # tableau récapitulatif
```

## Avec ConcurrentSim

L'extension se charge automatiquement avec `using ConcurrentSim` ; le cœur du
paquet n'en dépend pas.

```julia
using ConcurrentSim, ResumableFunctions, SimCollectors

sim = Simulation()
serveur = monitor(Resource(sim, 2); name = "serveur")   # à utiliser comme la ressource

@resumable function client(env, serveur)
    @yield request(serveur)          # enregistre file et niveau, et le temps d'attente
    @yield timeout(env, 1.0)
    @yield release(serveur)
end

# ... après run(sim, T) :
utilization(serveur)                 # fraction moyenne de la capacité occupée
timeaverage(serveur.queue)           # nombre moyen en file
mean(serveur.wait)                   # attente moyenne des requêtes servies
report(serveur)
```

- `Accumulate(sim, nom)` lit l'horloge : `update!(a, x)` utilise `now(sim)`, et
  `timeaverage(a)` intègre jusqu'à `now(sim)`.
- `cancel(serveur, req)` (abandon) met aussi la file à jour.
- `init!(serveur)` redémarre les trois collecteurs à `now(sim)` (fin du réchauffement).

**Comment ça marche.** ConcurrentSim n'offre pas de point d'accroche sur les
changements de niveau d'une ressource. Le moniteur enregistre l'état à chaque
`request`, `release` et `cancel` faits par son intermédiaire, et attache un
rappel (`append_callback`) à l'événement d'octroi. Plusieurs enregistrements au
même instant sont sans effet sur les intégrales (durée nulle). Les requêtes
faites directement sur `serveur.res` ne sont pas vues.

## Mise en garde statistique

`confint` suppose des observations i.i.d. — par exemple une moyenne par
réplication indépendante. À l'intérieur d'une même simulation, les temps
d'attente successifs sont fortement corrélés : la colonne `±95%` de `report`
appliquée à `serveur.wait` sous-estime alors l'incertitude. Utilisez des
réplications, ou `batchmeans` sur un `TallyStore`.

## Exemple et tests

```bash
julia --project=examples -e 'using Pkg; Pkg.instantiate()'
julia --project=examples examples/mm1.jl     # M/M/1 contre la théorie (Julia ≥ 1.11)
julia --project=. -e 'using Pkg; Pkg.test()'
```

Les tests valident l'extension sur des files M/M/1 et M/M/3 contre les valeurs
théoriques (intervalles de confiance à 99 % sur 20 réplications, flux
`RandomDataStreams.jl` à germe fixe).

## Licence

MIT
