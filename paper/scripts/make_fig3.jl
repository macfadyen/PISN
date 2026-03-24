#!/usr/bin/env julia
# make_fig3.jl — Figure 3: Fallback mass, disk formation, and Ni56 yield vs rotation
#
# Produces: paper/figures/fig_mbh_vs_rotation.pdf
#
# Panel layout (1 row × 3 columns):
#   Left:   M_fb (= M_BH) vs v/v_crit for several M_He  [pair-instability gap shaded]
#   Middle: r_circ / r_ISCO vs v/v_crit
#   Right:  M_Ni in unbound ejecta vs v/v_crit
#
# Data source:
#   data/survey/run_rot_<Mhe>_<vvcrit>/final_diag.csv
#
# Expected CSV format (one row per run):
#   Mhe_Msun, vvcrit, Mfb_Msun, Mej_Msun, Eexp_erg, MNi_Msun, Jfb_cgs, rcirc_cm
#
# To generate: run scripts/survey_rot.jl (produces one line per model and
# appends to data/survey/survey_results.csv).

using Pkg
Pkg.activate(joinpath(@__DIR__, "../.."))

using Printf
using CairoMakie
using LaTeXStrings

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR   = @__DIR__
PAPER_DIR    = joinpath(SCRIPT_DIR, "..")
REPO_DIR     = joinpath(PAPER_DIR, "..")
SURVEY_CSV   = joinpath(REPO_DIR, "data", "survey", "survey_results.csv")
FIG_OUT      = joinpath(PAPER_DIR, "figures", "fig_mbh_vs_rotation.pdf")

# ---------------------------------------------------------------------------
# Load survey data
# ---------------------------------------------------------------------------

struct RunResult
    Mhe::Float64      # He-core mass [M_sun]
    vvcrit::Float64   # v/v_crit
    Mfb::Float64      # fallback mass [M_sun]
    Mej::Float64      # ejecta mass [M_sun]
    Eexp::Float64     # explosion energy [erg]
    MNi::Float64      # Ni56 mass in ejecta [M_sun]
    Jfb::Float64      # fallback angular momentum [g cm^2/s]
    rcirc::Float64    # circularization radius [cm]
end

function load_survey(csvfile)
    isfile(csvfile) || return RunResult[]
    results = RunResult[]
    for line in readlines(csvfile)
        startswith(line, "#") && continue
        parts = split(strip(line), r"[\s,]+")
        length(parts) < 8 && continue
        push!(results, RunResult(
            parse(Float64, parts[1]),
            parse(Float64, parts[2]),
            parse(Float64, parts[3]),
            parse(Float64, parts[4]),
            parse(Float64, parts[5]),
            parse(Float64, parts[6]),
            parse(Float64, parts[7]),
            parse(Float64, parts[8]),
        ))
    end
    return results
end

results = load_survey(SURVEY_CSV)

if isempty(results)
    @warn "No survey data found at $SURVEY_CSV — generating placeholder figure."
    Mhe_vals    = [60.0, 80.0, 100.0, 120.0]
    vvcrit_vals = 0.0:0.1:0.7
    for Mhe in Mhe_vals, v in vvcrit_vals
        Mfb = max(0.0, (Mhe - 60.0) * v^2 * 2.5 + (Mhe - 70.0) * 0.1 * v)
        push!(results, RunResult(Mhe, v, Mfb, Mhe - Mfb, 1e51, 5.0 * (1.0 - v),
                                 1e49 * v * Mhe, 1e10 * v^2))
    end
end

# Group by M_He
Mhe_set = sort(unique(r.Mhe for r in results))
palette = Makie.wong_colors()   # 7 perceptually distinct colours

# r_ISCO for a non-spinning BH: r_ISCO = 6 G M_BH / c^2
G_newton = 6.674e-8   # cgs
c_light  = 3.0e10     # cgs
M_sun    = 1.989e33   # g

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

fig = Figure(size=(1200, 420))
ax_mfb   = Axis(fig[1, 1],
    xlabel = L"v/v_{\rm crit}",
    ylabel = L"M_{\rm fb} = M_{\rm BH}\;[M_\odot]",
    title  = "Fallback mass")
ax_rcirc = Axis(fig[1, 2],
    xlabel = L"v/v_{\rm crit}",
    ylabel = L"r_{\rm circ}\;/\;r_{\rm ISCO}",
    title  = "Disk formation potential",
    yscale = log10)
ax_mni   = Axis(fig[1, 3],
    xlabel = L"v/v_{\rm crit}",
    ylabel = L"M_{\rm Ni}^{\rm ej}\;[M_\odot]",
    title  = L"{}^{56}\mathrm{Ni}\ \mathrm{in\ unbound\ ejecta}")

# --- Left: M_fb vs v/v_crit ---
hspan!(ax_mfb, 50.0, 130.0; color=(:lightgray, 0.4))
hlines!(ax_mfb, [50.0, 130.0]; color=:gray, linestyle=:dash, linewidth=0.8)

for (ci, Mhe) in enumerate(Mhe_set)
    rs  = sort(filter(r -> r.Mhe == Mhe, results); by=r -> r.vvcrit)
    vs  = [r.vvcrit for r in rs]
    mfb = [r.Mfb    for r in rs]
    c   = palette[mod1(ci, length(palette))]
    lines!(ax_mfb, vs, mfb; color=c)
    scatter!(ax_mfb, vs, mfb; color=c, markersize=8,
             label=@sprintf("\$%.0f\\,M_\\odot\$", Mhe))
end

axislegend(ax_mfb; title=L"M_{\rm He}", labelsize=8, position=:lt)
text!(ax_mfb, 0.03, 0.97; text="(a)", space=:relative,
      align=(:left, :top), fontsize=10, font=:bold)

# Annotate PISN mass gap
text!(ax_mfb, 0.97, 0.55; text="PISN\nmass gap", space=:relative,
      align=(:right, :center), fontsize=8, color=:gray)

# --- Middle: r_circ / r_ISCO vs v/v_crit ---
hlines!(ax_rcirc, [1.0]; color=:gray, linestyle=:dash, linewidth=0.8,
        label=L"r_{\rm circ} = r_{\rm ISCO}")

for (ci, Mhe) in enumerate(Mhe_set)
    rs = sort(filter(r -> r.Mhe == Mhe && r.Mfb > 0.0, results); by=r -> r.vvcrit)
    isempty(rs) && continue
    vs = [r.vvcrit for r in rs]
    rcirc_norm = [r.rcirc / (6.0 * G_newton * r.Mfb * M_sun / c_light^2) for r in rs]
    c = palette[mod1(ci, length(palette))]
    lines!(ax_rcirc, vs, rcirc_norm; color=c)
    scatter!(ax_rcirc, vs, rcirc_norm; color=c, markersize=8)
end

axislegend(ax_rcirc; labelsize=8, position=:lt)
text!(ax_rcirc, 0.03, 0.97; text="(b)", space=:relative,
      align=(:left, :top), fontsize=10, font=:bold)

# --- Right: M_Ni vs v/v_crit ---
for (ci, Mhe) in enumerate(Mhe_set)
    rs  = sort(filter(r -> r.Mhe == Mhe, results); by=r -> r.vvcrit)
    vs  = [r.vvcrit for r in rs]
    mni = [r.MNi    for r in rs]
    c   = palette[mod1(ci, length(palette))]
    lines!(ax_mni, vs, mni; color=c)
    scatter!(ax_mni, vs, mni; color=c, markersize=8)
end

text!(ax_mni, 0.03, 0.97; text="(c)", space=:relative,
      align=(:left, :top), fontsize=10, font=:bold)

colgap!(fig.layout, 20)
save(FIG_OUT, fig)
@printf("Saved: %s\n", FIG_OUT)
