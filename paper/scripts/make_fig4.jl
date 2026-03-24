#!/usr/bin/env julia
# make_fig4.jl — Figure 4: Rotating PISN fate diagram
#
# Produces: paper/figures/fig_fate_diagram.pdf
#
# A 2D scatter/contour plot in the (M_He, v/v_crit) plane.
# Each model is plotted as a symbol colored by M_fb (fallback mass) and
# shaped by the qualitative fate:
#   o  (circle)   — complete PISN (M_fb = 0, no remnant)
#   ^  (triangle) — partial disruption + mass-gap BH
#   s  (square)   — pulsational PISN (PPISN)
#   x  (cross)    — direct collapse (no explosion)
#
# The M_fb = 50 M_sun contour is drawn as a dashed line to indicate the
# lower edge of the pair-instability gap.
#
# Data source: data/survey/survey_results.csv (same as make_fig3.jl)
# Fate classification: data/survey/survey_fates.csv
#   format: Mhe_Msun, vvcrit, fate
#   fate in {"PISN", "partial", "PPISN", "collapse"}

using Pkg
Pkg.activate(joinpath(@__DIR__, "../.."))

using Printf
using CairoMakie
using LaTeXStrings

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR  = @__DIR__
PAPER_DIR   = joinpath(SCRIPT_DIR, "..")
REPO_DIR    = joinpath(PAPER_DIR, "..")
SURVEY_CSV  = joinpath(REPO_DIR, "data", "survey", "survey_results.csv")
FATES_CSV   = joinpath(REPO_DIR, "data", "survey", "survey_fates.csv")
FIG_OUT     = joinpath(PAPER_DIR, "figures", "fig_fate_diagram.pdf")

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

struct RunResult
    Mhe::Float64
    vvcrit::Float64
    Mfb::Float64
    Mej::Float64
    Eexp::Float64
    MNi::Float64
    Jfb::Float64
    rcirc::Float64
end

function load_survey(csvfile)
    isfile(csvfile) || return RunResult[]
    out = RunResult[]
    for line in readlines(csvfile)
        startswith(line, "#") && continue
        p = split(strip(line), r"[\s,]+")
        length(p) < 8 && continue
        push!(out, RunResult(
            parse(Float64, p[1]), parse(Float64, p[2]),
            parse(Float64, p[3]), parse(Float64, p[4]),
            parse(Float64, p[5]), parse(Float64, p[6]),
            parse(Float64, p[7]), parse(Float64, p[8]),
        ))
    end
    return out
end

function load_fates(csvfile)
    isfile(csvfile) || return Dict{Tuple{Float64,Float64},String}()
    fates = Dict{Tuple{Float64,Float64},String}()
    for line in readlines(csvfile)
        startswith(line, "#") && continue
        p = split(strip(line), r"[\s,]+")
        length(p) < 3 && continue
        fates[(parse(Float64,p[1]), parse(Float64,p[2]))] = strip(p[3])
    end
    return fates
end

results = load_survey(SURVEY_CSV)
fates   = load_fates(FATES_CSV)

if isempty(results)
    @warn "No survey data — generating schematic placeholder."
    Mhe_vals    = [60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0]
    vvcrit_vals = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    for Mhe in Mhe_vals, v in vvcrit_vals
        Mfb  = max(0.0, (Mhe - 65.0) * v^2.2 * 3.0)
        fate = Mfb < 1.0    ? "PISN"    :
               Mfb < 130.0  ? "partial" :
               Mhe > 125.0  ? "collapse" : "PPISN"
        push!(results, RunResult(Mhe, v, Mfb, Mhe-Mfb, 1e51, 5.0*(1-v), 1e49*v, 1e10))
        fates[(Mhe, v)] = fate
    end
end

# ---------------------------------------------------------------------------
# Fate classification
# ---------------------------------------------------------------------------

function classify(Mhe, vvcrit, Mfb)
    haskey(fates, (Mhe, vvcrit)) && return fates[(Mhe, vvcrit)]
    Mfb < 1.0   && return "PISN"
    Mfb < 130.0 && return "partial"
    Mhe > 120.0 && vvcrit < 0.2 && return "collapse"
    return "PPISN"
end

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

fig = Figure(size=(750, 560))
ax  = Axis(fig[1, 1],
    xlabel = L"He-core mass $M_{\rm He}\;[M_\odot]$",
    ylabel = L"Rotation rate $v/v_{\rm crit}$",
    title  = "Rotating PISN fate diagram",
    titlesize = 14)

# Shade PISN mass-gap boundary region (M_He where non-rotating models form gap BHs)
vspan!(ax, 100.0, 130.0; color=(:gold, 0.07))
text!(ax, 115.0, 0.02; text="gap\nboundary",
      align=(:center, :bottom), fontsize=8, color=:goldenrod)

fate_markers = Dict(
    "PISN"     => :circle,
    "partial"  => :utriangle,
    "PPISN"    => :rect,
    "collapse" => :xcross,
)
fate_labels = Dict(
    "PISN"     => "Complete disruption (PISN)",
    "partial"  => "Partial disruption + mass-gap BH",
    "PPISN"    => "Pulsational PISN",
    "collapse" => "Direct collapse",
)
fate_sizes = Dict("PISN"=>14, "partial"=>16, "PPISN"=>14, "collapse"=>16)

# Scatter points grouped by fate for correct legend handling
for fate in ["PISN", "partial", "PPISN", "collapse"]
    rs = filter(r -> classify(r.Mhe, r.vvcrit, r.Mfb) == fate, results)
    isempty(rs) && continue
    mhe_v    = [r.Mhe    for r in rs]
    vvcrit_v = [r.vvcrit for r in rs]
    mfb_v    = [r.Mfb    for r in rs]
    scatter!(ax, mhe_v, vvcrit_v;
             color         = mfb_v,
             colormap      = Reverse(:plasma),
             colorrange    = (0.0, 130.0),
             marker        = fate_markers[fate],
             markersize    = fate_sizes[fate],
             strokecolor   = :black,
             strokewidth   = 0.5,
             label         = fate_labels[fate])
end

# M_fb contours at 50 and 130 M_sun
Mhe_unique    = sort(unique(r.Mhe    for r in results))
vvcrit_unique = sort(unique(r.vvcrit for r in results))
if length(Mhe_unique) > 2 && length(vvcrit_unique) > 2
    Mfb_grid = zeros(length(Mhe_unique), length(vvcrit_unique))
    for (i, M) in enumerate(Mhe_unique), (j, v) in enumerate(vvcrit_unique)
        matches = filter(r -> r.Mhe == M && r.vvcrit == v, results)
        Mfb_grid[i, j] = isempty(matches) ? 0.0 : first(matches).Mfb
    end
    contour!(ax, Mhe_unique, vvcrit_unique, Mfb_grid;
             levels=[50.0, 130.0],
             color=[:white, :cyan],
             linewidth=2.0)
end

# Colorbar
Colorbar(fig[1, 2];
    colormap  = Reverse(:plasma),
    limits    = (0.0, 130.0),
    label     = L"Fallback mass $M_{\rm fb}\;[M_\odot]$",
    width     = 15)

# Legend for fate markers
legend_entries = [
    MarkerElement(marker=fate_markers[f], color=:gray,
                  strokecolor=:black, strokewidth=0.5,
                  markersize=fate_sizes[f])
    for f in ["PISN", "partial", "PPISN", "collapse"]
]
legend_labels = [fate_labels[f] for f in ["PISN", "partial", "PPISN", "collapse"]]
Legend(fig[2, 1:2], legend_entries, legend_labels;
       orientation=:horizontal, labelsize=8, framevisible=false, tellwidth=false)

save(FIG_OUT, fig)
@printf("Saved: %s\n", FIG_OUT)
