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
Recipe
scheduled_alpha
BalancedRecipe
```

## Caller-driven training

```@docs
EmeansState
BalancedEmeansState
begin!
accumulate!
update!
step!
end_epoch!
finalize!
BatchStats
```

## Clustering.jl interface

`assignments`, `counts`, `wcounts`, `nclusters` and `KmeansResult` are
re-exported from Clustering.jl.

```@docs
KmeansResult(::EmeansResult, ::AbstractMatrix{<:Real})
```
