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

try
    using PythonCall
catch
    @warn "PythonCall not installed. Run: ] add PythonCall CondaPkg"
    exit(1)
end

const plt = pyimport("matplotlib.pyplot")
const np  = pyimport("numpy")
const col = pyimport("matplotlib.colors")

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
# Load data (same RunResult struct as make_fig3.jl)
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
        Mfb = max(0.0, (Mhe - 65.0) * v^2.2 * 3.0)
        fate = Mfb < 1.0   ? "PISN"    :
               Mfb < 130.0 ? "partial" :
               Mhe > 125.0 ? "collapse" : "PPISN"
        push!(results, RunResult(Mhe, v, Mfb, Mhe-Mfb, 1e51, 5.0*(1-v), 1e49*v, 1e10))
        fates[(Mhe, v)] = fate
    end
end

# ---------------------------------------------------------------------------
# Classify fallback mass into discrete fate if fates CSV is empty
# ---------------------------------------------------------------------------

function classify(Mhe, vvcrit, Mfb)
    haskey(fates, (Mhe, vvcrit)) && return fates[(Mhe, vvcrit)]
    Mfb < 1.0  && return "PISN"
    Mfb < 50.0 && return "partial"   # below gap
    Mfb < 130.0 && return "partial"  # inside gap
    Mhe > 120.0 && vvcrit < 0.2 && return "collapse"
    return "PPISN"
end

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 6))

# Colormap for M_fb
norm = col.Normalize(vmin=0.0, vmax=130.0)
cmap = plt.get_cmap("plasma_r")

fate_markers = Dict(
    "PISN"    => "o",
    "partial" => "^",
    "PPISN"   => "s",
    "collapse"=> "X",
)
fate_labels = Dict(
    "PISN"    => "Complete disruption (PISN)",
    "partial" => "Partial disruption + mass-gap BH",
    "PPISN"   => "Pulsational PISN",
    "collapse"=> "Direct collapse",
)
fate_sizes  = Dict("PISN"=>80, "partial"=>100, "PPISN"=>80, "collapse"=>100)

plotted_fates = Set{String}()
for r in results
    fate   = classify(r.Mhe, r.vvcrit, r.Mfb)
    marker = get(fate_markers, fate, "o")
    sz     = get(fate_sizes,   fate, 80)
    fc     = cmap(norm(r.Mfb))
    label  = fate in plotted_fates ? nothing : get(fate_labels, fate, fate)
    kw = label === nothing ? Dict() : Dict("label" => label)
    sc = ax.scatter([r.Mhe], [r.vvcrit];
                    c=[r.Mfb], cmap="plasma_r", vmin=0.0, vmax=130.0,
                    marker=marker, s=sz, edgecolors="k", linewidths=0.5,
                    zorder=5)
    push!(plotted_fates, fate)
end

# Contour at M_fb = 50 M_sun (lower edge of pair-instability gap)
# Build a grid and interpolate
Mhe_unique    = sort(unique(r.Mhe    for r in results))
vvcrit_unique = sort(unique(r.vvcrit for r in results))
if length(Mhe_unique) > 2 && length(vvcrit_unique) > 2
    Mfb_grid = zeros(length(Mhe_unique), length(vvcrit_unique))
    for (i, M) in enumerate(Mhe_unique), (j, v) in enumerate(vvcrit_unique)
        matches = filter(r -> r.Mhe == M && r.vvcrit == v, results)
        Mfb_grid[i, j] = isempty(matches) ? 0.0 : first(matches).Mfb
    end
    ax.contour(np.array(Mhe_unique), np.array(vvcrit_unique), np.array(Mfb_grid)';
               levels=[50.0, 130.0], colors=["white", "cyan"],
               linewidths=[2.0, 1.5], linestyles=["--", "-."])
    ax.clabel(ax.contour(np.array(Mhe_unique), np.array(vvcrit_unique),
                         np.array(Mfb_grid)'; levels=[50.0, 130.0],
                         colors=["white", "cyan"], linewidths=[0.0]);
              fmt=Dict(50.0 => raw"$M_{\rm fb}=50\,M_\odot$",
                       130.0 => raw"$M_{\rm fb}=130\,M_\odot$"),
              inline=true, fontsize=9)
end

# Colorbar
sm = plt.cm.ScalarMappable(cmap="plasma_r"; norm=norm)
sm.set_array(pylist([]))
cb = fig.colorbar(sm; ax=ax, pad=0.01)
cb.set_label(raw"Fallback mass $M_{\rm fb}\;[M_\odot]$")
cb.ax.axhline(50.0;  color="white", linewidth=1.5, linestyle="--")
cb.ax.axhline(130.0; color="cyan",  linewidth=1.5, linestyle="-.")

# Legend for markers (fate classification)
for (fate, label) in sort(collect(fate_labels); by=x->x[1])
    marker = get(fate_markers, fate, "o")
    ax.scatter([], []; marker=marker, color="gray",
               edgecolors="k", s=get(fate_sizes, fate, 80), label=label)
end
ax.legend(loc="lower right", fontsize=8, framealpha=0.7)

# Axis labels
ax.set_xlabel(raw"He-core mass $M_{\rm He}\;[M_\odot]$", fontsize=12)
ax.set_ylabel(raw"Rotation rate $v/v_{\rm crit}$",        fontsize=12)
ax.set_title("Rotating PISN fate diagram", fontsize=13)

# Annotate the mass gap region on y-axis right side
ax2 = ax.twinx()
ax2.set_ylim(ax.get_ylim())
ax2.set_yticks([])
# shade mass gap (Mhe axis where non-rotating models produce gap BHs: ~100-130 Msun)
ax.axvspan(100.0, 130.0; alpha=0.07, color="yellow", zorder=0)
ax.text(115.0, 0.02, "gap\nboundary"; ha="center", va="bottom", fontsize=8,
        color="goldenrod")

plt.tight_layout()
plt.savefig(FIG_OUT; bbox_inches="tight", dpi=200)
@printf("Saved: %s\n", FIG_OUT)
plt.close(fig)
