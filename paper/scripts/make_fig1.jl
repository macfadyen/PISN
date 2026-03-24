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

# ---------------------------------------------------------------------------
# Matplotlib via PythonCall (or fallback message if not available)
# ---------------------------------------------------------------------------

try
    using PythonCall
    using CondaPkg
catch
    @warn "PythonCall / CondaPkg not installed. Install with: ] add PythonCall CondaPkg"
    @warn "Then: using CondaPkg; CondaPkg.add(\"matplotlib\")"
    exit(1)
end

const plt = pyimport("matplotlib.pyplot")
const cm  = pyimport("matplotlib.cm")
const col = pyimport("matplotlib.colors")
const np  = pyimport("numpy")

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

"""Load all snapshots from a run directory, return sorted list of (t, fname)."""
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

    # Compute radially-averaged xi_O profile: average over z columns
    xi_O_ravg = zeros(nr)
    for i in 1:nr
        rho_col  = U[1, i, :]
        xiO_col  = U[6, i, :] ./ (rho_col .+ 1e-40)
        xi_O_ravg[i] = sum(xiO_col) / nz
    end

    # Find outermost r where xi_O > 0.5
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

# Find snapshot nearest t=50 s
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
rho2d = U50[1, :, :]   # density map (interior, nr × nz)

# ---------------------------------------------------------------------------
# Load time series of E_exp and M_Ni from all snapshots
# ---------------------------------------------------------------------------

@printf("Computing E_exp(t) and M_Ni(t) from 512² snapshots...\n")
ts_nr = Float64[]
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
gilmer_res    = Float64[]   # effective resolution in cm (fill in manually)
gilmer_depths = Float64[]

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

@printf("Building figure...\n")

fig = plt.figure(figsize=(12, 5))
gs  = fig.add_gridspec(2, 2; width_ratios=pylist([1.2, 1]), hspace=0.45, wspace=0.35)

ax_map = fig.add_subplot(gs[:, 0])    # left: full-height 2D density map
ax_e   = fig.add_subplot(gs[0, 1])    # top-right: E_exp(t)
ax_rt  = fig.add_subplot(gs[1, 1])    # bottom-right: RT convergence

# --- Left panel: 2D density map ---
log_rho = np.log10(np.array(rho2d) .+ 1e-10)
r_km = np.array(r) ./ 1e5
z_km = np.array(z) ./ 1e5
vmin, vmax = -2.0, 7.0
im = ax_map.pcolormesh(r_km, z_km, log_rho';
                        cmap="inferno", vmin=vmin, vmax=vmax, shading="auto")
fig.colorbar(im; ax=ax_map, label=raw"$\log_{10}(\rho\;[\mathrm{g\,cm^{-3}}])$")
ax_map.set_xlabel(raw"$r\;[10^5\,\mathrm{cm}]$")
ax_map.set_ylabel(raw"$z\;[10^5\,\mathrm{cm}]$")
ax_map.set_title(@sprintf("Non-rotating PISN,  \$t = %.0f\$ s", t_50))
ax_map.set_aspect("equal")

# Mark He-core and O-core radii
R_He_km = 2e10 / 1e5
R_O_km  = 1e10 / 1e5
for R, ls, lab in [(R_He_km, "--", raw"$R_{\rm He}$"),
                   (R_O_km,  ":",  raw"$R_{\rm O}$")]
    theta_arr = np.linspace(0, np.pi/2, 100)
    ax_map.plot(R .* np.cos(theta_arr), R .* np.sin(theta_arr);
                color="white", linestyle=ls, linewidth=1, label=lab)
end
ax_map.legend(loc="upper right", fontsize=8, framealpha=0.4)

# --- Top-right: E_exp and M_Ni vs time ---
ax_e2 = ax_e.twinx()
l1,  = ax_e.plot(ts_nr, Eexp_nr ./ 1e51; color="tab:blue", label=raw"$E_{\rm exp}$ (this work)")
l2,  = ax_e2.plot(ts_nr, MNi_nr;         color="tab:orange", label=raw"$M_{\rm Ni}$ (this work)")
if !isempty(heger_t)
    l3, = ax_e.plot(heger_t, heger_Eexp ./ 1e51; color="tab:blue", linestyle="--",
                    label=raw"$E_{\rm exp}$ Heger+2002")
end
if !isempty(heger_t2)
    l4, = ax_e2.plot(heger_t2, heger_MNi; color="tab:orange", linestyle="--",
                     label=raw"$M_{\rm Ni}$ Heger+2002")
end
ax_e.set_xlabel(raw"$t\;[\mathrm{s}]$")
ax_e.set_ylabel(raw"$E_{\rm exp}\;[10^{51}\,\mathrm{erg}]$", color="tab:blue")
ax_e2.set_ylabel(raw"$M_{\rm Ni}\;[M_\odot]$", color="tab:orange")
ax_e.tick_params(axis="y", labelcolor="tab:blue")
ax_e2.tick_params(axis="y", labelcolor="tab:orange")
ax_e.set_title("Explosion diagnostics")

# --- Bottom-right: RT mixing extent convergence ---
res_vals = [128.0^2, 256.0^2, 512.0^2]
valid = .!isnan.(res_depths)
ax_rt.scatter(res_vals[valid], res_depths[valid] ./ 1e9;
              marker="o", color="tab:blue", zorder=5, label="WENO5-Z (this work)")
if !isempty(gilmer_res)
    ax_rt.scatter(gilmer_res, gilmer_depths ./ 1e9;
                  marker="s", color="gray", facecolors="none", label="PPM (Gilmer+2017)")
end
ax_rt.set_xscale("log")
ax_rt.set_xlabel("Grid cells (total)")
ax_rt.set_ylabel(raw"RT mixing depth $[10^9\,\mathrm{cm}]$")
ax_rt.set_title("RT convergence at \$t = 80\$ s")
ax_rt.legend(fontsize=8)

# Label panels
for (ax, lbl) in [(ax_map, "(a)"), (ax_e, "(b)"), (ax_rt, "(c)")]
    ax.text(0.03, 0.97, lbl; transform=ax.transAxes, fontsize=10,
            verticalalignment="top", fontweight="bold")
end

plt.savefig(FIG_OUT; bbox_inches="tight", dpi=200)
@printf("Saved: %s\n", FIG_OUT)
plt.close(fig)
