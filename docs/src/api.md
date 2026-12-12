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
EMeans.begin!
EMeans.accumulate!
EMeans.update!
EMeans.step!
EMeans.end_epoch!
EMeans.finalize!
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
