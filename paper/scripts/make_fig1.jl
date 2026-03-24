#!/usr/bin/env julia
# make_fig1.jl — Figure 1: Non-rotating PISN validation
#
# Produces: paper/figures/fig_validation.pdf
#
# Panel layout (2 columns):
#   Left:          2D density map at t=50 s
#   Top-right:     E_exp(t) and M_Ni(t) vs published 1D results
#   Bottom-right:  RT mixing extent vs resolution (convergence study)
#
# Data sources:
#   data/snapshots/run_nr/           — non-rotating 128/256/512 runs
#   data/reference/chen2011_*.csv    — digitized Chen+2011 data
#   data/reference/gilmer2017_*.csv  — digitized Gilmer+2017 data
#   data/reference/heger2002_1d.csv  — 1D KEPLER reference (Heger & Woosley 2002)
#
# Run after:
#   julia --project=../.. ../scripts/run_pisn_nr.jl nr=512 nz=512 outdir=../../data/snapshots/run_nr_512
#   julia --project=../.. ../scripts/run_pisn_nr.jl nr=256 nz=256 outdir=../../data/snapshots/run_nr_256
#   julia --project=../.. ../scripts/run_pisn_nr.jl nr=128 nz=128 outdir=../../data/snapshots/run_nr_128

using Pkg
Pkg.activate(joinpath(@__DIR__, "../.."))

using PISN
using HDF5
using Printf
using CairoMakie
using LaTeXStrings

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

SCRIPT_DIR   = @__DIR__
PAPER_DIR    = joinpath(SCRIPT_DIR, "..")
REPO_DIR     = joinpath(PAPER_DIR, "..")
DATA_DIR     = joinpath(REPO_DIR, "data")
SNAP_NR_512  = joinpath(DATA_DIR, "snapshots", "run_nr_512")
SNAP_NR_256  = joinpath(DATA_DIR, "snapshots", "run_nr_256")
SNAP_NR_128  = joinpath(DATA_DIR, "snapshots", "run_nr_128")
REF_DIR      = joinpath(DATA_DIR, "reference")
FIG_OUT      = joinpath(PAPER_DIR, "figures", "fig_validation.pdf")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

"""Load all snapshots from a run directory, return sorted list of filenames."""
function list_snaps(snapdir)
    fnames = filter(f -> endswith(f, ".h5"), readdir(snapdir; join=true))
    sort!(fnames)
    return fnames
end

"""Read a snapshot and return (U_interior, grid_meta, t)."""
function load_snap(fname)
    U, meta, t, step = read_snapshot(fname)
    return U, meta, t
end

"""
    rt_mixing_depth(U, meta) → depth [cm]

Measure RT mixing depth as the radius at which the mean (azimuthally averaged
over z) O mass fraction first drops below 0.5 when scanning outward from center.
"""
function rt_mixing_depth(U, meta)
    nr, nz = meta.nr, meta.nz
    dr, dz = meta.dr, meta.dz
    r_min  = meta.r_min
    r      = [r_min + (i - 0.5)*dr for i in 1:nr]

    xi_O_ravg = zeros(nr)
    for i in 1:nr
        rho_col  = U[1, i, :]
        xiO_col  = U[6, i, :] ./ (rho_col .+ 1e-40)
        xi_O_ravg[i] = sum(xiO_col) / nz
    end

    depth = 0.0
    for i in nr:-1:1
        if xi_O_ravg[i] > 0.5
            depth = r[i]
            break
        end
    end
    return depth
end

# ---------------------------------------------------------------------------
# Load final snapshot for 2D density map
# ---------------------------------------------------------------------------

@printf("Loading 512² final snapshot for density map...\n")
snaps_512 = list_snaps(SNAP_NR_512)
isempty(snaps_512) && error("No snapshots found in $SNAP_NR_512 — run the simulation first.")

t_target = 50.0
snap_50 = snaps_512[1]
t_50    = 0.0
for f in snaps_512
    _, meta, t = load_snap(f)
    if abs(t - t_target) < abs(t_50 - t_target)
        snap_50 = f
        t_50    = t
    end
end
@printf("  Using snapshot: %s  (t=%.1f s)\n", basename(snap_50), t_50)

U50, meta50, _ = load_snap(snap_50)
nr, nz = meta50.nr, meta50.nz
dr, dz = meta50.dr, meta50.dz
r = [meta50.r_min + (i - 0.5)*dr for i in 1:nr]
z = [meta50.z_min + (j - 0.5)*dz for j in 1:nz]
rho2d = U50[1, :, :]   # density map (nr × nz)

# ---------------------------------------------------------------------------
# Load time series of E_exp and M_Ni from all snapshots
# ---------------------------------------------------------------------------

@printf("Computing E_exp(t) and M_Ni(t) from 512² snapshots...\n")
ts_nr   = Float64[]
Eexp_nr = Float64[]
MNi_nr  = Float64[]

for f in snaps_512
    U, meta, t = load_snap(f)
    grid = CylGrid(meta.nr, meta.nz, meta.dr, meta.dz;
                   r_min=meta.r_min, z_min=meta.z_min, gamma=Float64(-1))
    diag = explosion_diagnostics(U, grid)
    push!(ts_nr, t)
    push!(Eexp_nr, diag.E_exp)
    push!(MNi_nr,  diag.M_Ni / 1.989e33)
end

# ---------------------------------------------------------------------------
# Load reference data (digitized from literature)
# ---------------------------------------------------------------------------

function load_csv_cols(fname, col1, col2)
    isfile(fname) || return Float64[], Float64[]
    lines = readlines(fname)
    xs, ys = Float64[], Float64[]
    for l in lines
        startswith(l, "#") && continue
        parts = split(strip(l), r"[\s,]+")
        length(parts) < max(col1, col2) && continue
        push!(xs, parse(Float64, parts[col1]))
        push!(ys, parse(Float64, parts[col2]))
    end
    return xs, ys
end

heger_t, heger_Eexp = load_csv_cols(joinpath(REF_DIR, "heger2002_eexp.csv"), 1, 2)
heger_t2, heger_MNi = load_csv_cols(joinpath(REF_DIR, "heger2002_mni.csv"),  1, 2)

# ---------------------------------------------------------------------------
# RT mixing extent vs resolution
# ---------------------------------------------------------------------------

@printf("Computing RT mixing depths for convergence study...\n")

function final_rt_depth(snapdir)
    snaps = list_snaps(snapdir)
    isempty(snaps) && return NaN
    U, meta, _ = load_snap(last(snaps))
    return rt_mixing_depth(U, meta)
end

res_labels = ["128²", "256²", "512²"]
res_depths = [
    final_rt_depth(SNAP_NR_128),
    final_rt_depth(SNAP_NR_256),
    final_rt_depth(SNAP_NR_512),
]
# TODO: add Gilmer+2017 reference depths (digitize from their Figure 8)
gilmer_res    = Float64[]
gilmer_depths = Float64[]

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

@printf("Building figure...\n")

fig = Figure(size=(1100, 480))

# Left panel: 2D density map spanning both rows
left_gl = fig[1:2, 1] = GridLayout()
ax_map = Axis(left_gl[1, 1],
    xlabel = L"r\;[10^5\,\mathrm{cm}]",
    ylabel = L"z\;[10^5\,\mathrm{cm}]",
    title  = @sprintf("Non-rotating PISN,  \$t = %.0f\$ s", t_50),
    aspect = DataAspect())

r_km    = r ./ 1e5
z_km    = z ./ 1e5
log_rho = log10.(max.(rho2d, 1e-10))
hm = heatmap!(ax_map, r_km, z_km, log_rho; colormap=:inferno, colorrange=(-2.0, 7.0))
Colorbar(left_gl[1, 2], hm; label=L"\log_{10}(\rho\;[\mathrm{g\,cm^{-3}}])")

# Quarter-circle arcs for He and O core radii
θ = range(0, π/2, 100)
lines!(ax_map, (2e10/1e5) .* cos.(θ), (2e10/1e5) .* sin.(θ);
       color=:white, linestyle=:dash, linewidth=1, label=L"R_{\rm He}")
lines!(ax_map, (1e10/1e5) .* cos.(θ), (1e10/1e5) .* sin.(θ);
       color=:white, linestyle=:dot, linewidth=1, label=L"R_{\rm O}")
axislegend(ax_map; position=:rt, labelsize=8, backgroundcolor=(:white, 0.4))

text!(ax_map, 0.03, 0.97; text="(a)", space=:relative,
      align=(:left, :top), fontsize=10, font=:bold, color=:white)

# Top-right: E_exp(t) and M_Ni(t) with twin y-axes
ax_e  = Axis(fig[1, 2],
    xlabel         = L"t\;[\mathrm{s}]",
    ylabel         = L"E_{\rm exp}\;[10^{51}\,\mathrm{erg}]",
    yticklabelcolor = :blue,
    ylabelcolor     = :blue,
    title           = "Explosion diagnostics")
ax_e2 = Axis(fig[1, 2],
    yaxisposition   = :right,
    ylabel          = L"M_{\rm Ni}\;[M_\odot]",
    yticklabelcolor = :orange,
    ylabelcolor     = :orange,
    ygridvisible    = false)
hidespines!(ax_e2, :l, :t, :b)
hidexdecorations!(ax_e2)
linkxaxes!(ax_e, ax_e2)

l1 = lines!(ax_e, ts_nr, Eexp_nr ./ 1e51; color=:blue,
            label=L"E_{\rm exp}\ \mathrm{(this\ work)}")
l2 = lines!(ax_e2, ts_nr, MNi_nr;         color=:orange,
            label=L"M_{\rm Ni}\ \mathrm{(this\ work)}")
if !isempty(heger_t)
    l3 = lines!(ax_e, heger_t, heger_Eexp ./ 1e51; color=:blue, linestyle=:dash,
                label=L"E_{\rm exp}\ \mathrm{Heger{+}2002}")
end
if !isempty(heger_t2)
    l4 = lines!(ax_e2, heger_t2, heger_MNi; color=:orange, linestyle=:dash,
                label=L"M_{\rm Ni}\ \mathrm{Heger{+}2002}")
end

text!(ax_e, 0.03, 0.97; text="(b)", space=:relative,
      align=(:left, :top), fontsize=10, font=:bold)

# Bottom-right: RT mixing extent convergence
ax_rt = Axis(fig[2, 2],
    xlabel = "Grid cells (total)",
    ylabel = L"RT mixing depth $[10^9\,\mathrm{cm}]$",
    title  = L"RT convergence at $t = 80$ s",
    xscale = log10)

res_vals = [128.0^2, 256.0^2, 512.0^2]
valid = .!isnan.(res_depths)
scatter!(ax_rt, res_vals[valid], res_depths[valid] ./ 1e9;
         color=:blue, marker=:circle, markersize=10, label="WENO5-Z (this work)")
if !isempty(gilmer_res)
    scatter!(ax_rt, gilmer_res, gilmer_depths ./ 1e9;
             color=:gray, marker=:rect, markersize=10,
             strokecolor=:gray, strokewidth=1, label="PPM (Gilmer+2017)")
end
axislegend(ax_rt; labelsize=8)

text!(ax_rt, 0.03, 0.97; text="(c)", space=:relative,
      align=(:left, :top), fontsize=10, font=:bold)

# Column spacing
colgap!(fig.layout, 1, 20)
rowgap!(fig.layout, 1, 20)

save(FIG_OUT, fig)
@printf("Saved: %s\n", FIG_OUT)
