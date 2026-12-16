# API Reference

```@docs
EMeans
```

## Clustering

```@docs
emeans
EmeansResult
assign
EpochStats
```

## Balanced e-means

```@docs
emeans_balanced
BalancedEmeansResult
BalancedEpochStats
CapStats
```

## Training plans

```@docs
EMeans.Recipe
scheduled_alpha
BalancedRecipe
```

## Caller-driven training

```@docs
EmeansState
BalancedEmeansState
start_training!
train_on_batch!
finish_pass!
finish_training!
assign_batch_and_accumulate_statistics!
move_centroids_toward_batch_means!
revive_underused_clusters_when_due!
BatchStats
```

## Approximate search (IVF-Flat)

```@docs
IndexIVFFlat
EMeans.add!
EMeans.search_2nn
```

## Clustering.jl interface

Clustering.jl is not a dependency. When it is loaded, a package extension
adds:

- methods of `Clustering.assignments`, `counts`, `wcounts` and `nclusters` for
  [`EmeansResult`](@ref) and [`BalancedEmeansResult`](@ref). `assignments`
  throws when the labels were not captured, where the field is `nothing`;
- `KmeansResult(r::EmeansResult, X)`, which converts to Clustering.jl's
  `KmeansResult` for code that dispatches on it. `X` is the training data;
  the costs are the squared distances of its points to the centroids they
  are labelled with. Every point must have a label;
- the seeding algorithms of Clustering.jl as `init` (`:kmcen`, or any
  `SeedingAlgorithm`).
