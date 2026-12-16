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

`assignments`, `counts`, `wcounts`, `nclusters` and `KmeansResult` are
re-exported from Clustering.jl.

```@docs
KmeansResult(::EmeansResult, ::AbstractMatrix{<:Real})
```
