using Documenter
using DocumenterVitepress
using EMeans

const REPO = "github.com/ymiftah/EMeans.jl"

pages = [
    "Home" => "index.md",
    "Guide" => "guide.md",
    "Balanced e-means" => "balanced.md",
    "Algorithm" => "algorithm.md",
    "Benchmarks" => "benchmarks.md",
    "API Reference" => "api.md",
]

makedocs(;
    sitename = "EMeans.jl",
    authors = "ymiftah and contributors",
    modules = [EMeans],
    format = DocumenterVitepress.MarkdownVitepress(;
        repo = REPO, devbranch = "main", devurl = "dev"
    ),
    pages,
    checkdocs = :exports,
)

DocumenterVitepress.deploydocs(;
    repo = REPO,
    target = joinpath(@__DIR__, "build"),
    branch = "gh-pages",
    devbranch = "main",
    push_preview = true,
)
