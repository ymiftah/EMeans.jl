using Documenter
using DocumenterVitepress
using Literate
using EMeans

const REPO = "github.com/ymiftah/EMeans.jl"
const SRC = joinpath(@__DIR__, "src")
const LITERATE = joinpath(@__DIR__, "literate")
const GENERATED = joinpath(SRC, "generated")

# Convert every `docs/literate/**/*.jl` script into a Documenter page under
# `docs/src/generated/`, keeping the sub-directory. The code is run by Documenter
# (`@example` blocks), not by Literate.
rm(GENERATED; force=true, recursive=true)
for (root, _, files) in walkdir(LITERATE), file in files
    endswith(file, ".jl") || continue
    script = joinpath(root, file)
    rel = relpath(script, @__DIR__)
    outdir = joinpath(GENERATED, relpath(root, LITERATE))
    # The generated page has no counterpart under `docs/src` on GitHub, so hide the
    # generic "Edit this page" link and point to the Literate script instead.
    header = "```@raw html\n---\neditLink: false\n---\n```\n\n"
    footer = """

    ---

    *This page was generated with [Literate.jl](https://github.com/fredrikekre/Literate.jl)
    from [`docs/$(rel)`](https://$(REPO)/blob/main/docs/$(rel)); the raw script is
    [here](https://raw.githubusercontent.com/ymiftah/EMeans.jl/main/docs/$(rel)).*
    """
    Literate.markdown(
        script,
        outdir;
        flavor=Literate.DocumenterFlavor(),
        credit=false,
        repo_root_url="https://$(REPO)/blob/main",
        postprocess=content -> header * content * footer,
    )
end

# Entries whose file does not exist are skipped, so a missing page never breaks the build.
page(title, path) = isfile(joinpath(SRC, path)) ? [title => path] : Pair{String,Any}[]
section(title, entries...) = begin
    items = reduce(vcat, entries; init=Pair{String,Any}[])
    isempty(items) ? Pair{String,Any}[] : [title => items]
end

pages = reduce(
    vcat,
    [
        page("Home", "index.md"),
        page("Getting started", "generated/tutorials/getting_started.md"),
        section(
            "Examples",
            page("e-means playground", "generated/examples/playground.md"),
            page("Balanced playground", "generated/examples/balanced_playground.md"),
        ),
        section(
            "Manual",
            page("Guide", "guide.md"),
            page("Balanced clustering", "balanced.md"),
            page("GPU arrays", "gpu.md"),
            page("How it works", "algorithm.md"),
            page("IVF", "ivf.md"),
        ),
        page("Benchmarks", "benchmarks.md"),
        page("Coming from Python", "python.md"),
        page("Reference", "api.md"),
    ];
    init=Pair{String,Any}[],
)

makedocs(;
    sitename="EMeans.jl",
    authors="ymiftah and contributors",
    modules=[EMeans],
    format=DocumenterVitepress.MarkdownVitepress(;
        repo=REPO, devbranch="main", devurl="dev"
    ),
    pages,
    checkdocs=:exports,
)

DocumenterVitepress.deploydocs(;
    repo=REPO,
    target=joinpath(@__DIR__, "build"),
    branch="gh-pages",
    devbranch="main",
    push_preview=true,
)
