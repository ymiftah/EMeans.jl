using Documenter
using EMeans

makedocs(;
    sitename="EMeans.jl",
    modules=[EMeans],
    format=Documenter.HTML(; prettyurls=get(ENV, "CI", "false") == "true"),
    pages=[
        "Home" => "index.md",
        "Guide" => "guide.md",
        "Balanced clustering" => "balanced.md",
        "GPU arrays" => "gpu.md",
        "How it works" => "algorithm.md",
        "Benchmarks" => "benchmarks.md",
        "Reference" => "api.md",
    ],
    checkdocs=:exports,
)
