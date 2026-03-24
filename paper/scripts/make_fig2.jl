#!/usr/bin/env julia
# make_fig2.jl — Figure 2: Rotating PISN morphology (fiducial model)
#
# Produces: paper/figures/fig_rotating_pisn.pdf
#
# Panel layout (3 columns × 3 rows):
#   Columns: t = -5 s (pre-bounce), t = 0 (max compression), t = 30 s (expansion)
#   Rows:    log density,  temperature,  X_Ni (Ni56 mass fraction)
#
# The Be=0 (Bernoulli) contour is overlaid on each panel to show the
# bound/unbound boundary.
#
# Data source:
#   data/snapshots/run_rot_100_0.5/   — fiducial rotating run
#     (Mhe=100 Msun, v/vcrit=0.5, 512x512)
#
# Run after:
#   julia --project=../.. ../scripts/run_pisn_rot.jl nr=512 nz=512 \
#         Mhe=1.99e35 vvcrit=0.5 outdir=../../data/snapshots/run_rot_100_0.5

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

SCRIPT_DIR = @__DIR__
PAPER_DIR  = joinpath(SCRIPT_DIR, "..")
REPO_DIR   = joinpath(PAPER_DIR, "..")
DATA_DIR   = joinpath(REPO_DIR, "data")
SNAP_DIR   = joinpath(DATA_DIR, "snapshots", "run_rot_100_0.5")
FIG_OUT    = joinpath(PAPER_DIR, "figures", "fig_rotating_pisn.pdf")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

function list_snaps(snapdir)
    fnames = filter(f -> endswith(f, ".h5"), readdir(snapdir; join=true))
    sort!(fnames)
    return fnames
end

function load_snap(fname)
    U, meta, t, _ = read_snapshot(fname)
    return U, meta, t
end

"""Find snapshot closest to target time t."""
function snap_at(snaps, t_target)
    best = snaps[1]
    best_t = Inf
    for f in snaps
        _, _, t = load_snap(f)
        if abs(t - t_target) < abs(best_t - t_target)
            best   = f
            best_t = t
        end
    end
    return best, best_t
end

"""Compute Ni56 mass fraction from conserved variables."""
function xni_map(U)
    rho   = U[1, :, :]
    xi_O  = U[6, :, :] ./ (rho .+ 1e-40)
    xi_Si = U[7, :, :] ./ (rho .+ 1e-40)
    return max.(1.0 .- xi_O .- xi_Si, 0.0)
end

"""Recover temperature from conserved state using Stage 1 EOS."""
function temp_map(U)
    nr, nz = size(U, 2), size(U, 3)
    T2d = zeros(nr, nz)
    for j in 1:nz, i in 1:nr
        rho   = U[1, i, j]
        rhoe  = U[5, i, j]
        xi_O  = U[6, i, j] / (rho + 1e-40)
        xi_Si = U[7, i, j] / (rho + 1e-40)
        T2d[i, j] = temperature_from_energy(rho, rhoe, xi_O, xi_Si)
    end
    return T2d
end

"""Compute Bernoulli parameter map (no gravity for now; TODO: include phi)."""
function bernoulli_map(U, meta)
    rho  = U[1, :, :]
    vr   = U[2, :, :] ./ (rho .+ 1e-40)
    vz   = U[3, :, :] ./ (rho .+ 1e-40)
    vphi = U[4, :, :] ./ (rho .+ 1e-40)
    E    = U[5, :, :]
    ke   = 0.5 .* (vr.^2 .+ vz.^2 .+ vphi.^2)
    eps  = E ./ (rho .+ 1e-40) .- ke

    # Approximate P from internal energy (Stage 1 EOS not vectorized here;
    # use ideal-gas P ≈ (gamma-1)*rho*eps for a rough Be=0 contour)
    gamma_eff_approx = 4.0/3.0
    P  = (gamma_eff_approx - 1.0) .* rho .* eps
    Be = ke .+ eps .+ P ./ (rho .+ 1e-40)
    return Be
end

# ---------------------------------------------------------------------------
# Load snapshots
# ---------------------------------------------------------------------------

@printf("Loading rotating PISN snapshots from %s\n", SNAP_DIR)
snaps = list_snaps(SNAP_DIR)
isempty(snaps) && error("No snapshots in $SNAP_DIR — run the simulation first.")

t_targets  = [-5.0, 0.0, 30.0]
snap_files = String[]
snap_times = Float64[]
for t_tgt in t_targets
    f, t_found = snap_at(snaps, t_tgt)
    push!(snap_files, f)
    push!(snap_times, t_found)
    @printf("  t=%.1f s → %s (t=%.1f)\n", t_tgt, basename(f), t_found)
end

# ---------------------------------------------------------------------------
# Build figure
# ---------------------------------------------------------------------------

nrows = 3
ncols = 3

row_titles = [
    L"\log_{10}(\rho\;[\mathrm{g\,cm^{-3}}])",
    L"T\;[10^9\,\mathrm{K}]",
    L"X_{\rm Ni}",
]
col_titles = [
    L"Pre-bounce  ($t = -5$ s)",
    L"Max compression ($t = 0$ s)",
    L"Expansion ($t = 30$ s)",
]
cmaps  = [:inferno, :plasma, :viridis]
vlims  = [(-3.0, 8.0), (0.0, 5.0), (0.0, 1.0)]

fig = Figure(size=(1300, 950))

# Pre-allocate axes array
axes = Matrix{Axis}(undef, nrows, ncols)
for ri in 1:nrows, ci in 1:ncols
    axes[ri, ci] = Axis(fig[ri, ci],
        aspect         = DataAspect(),
        xlabel         = ri == nrows ? L"r\;[10^9\,\mathrm{cm}]" : "",
        ylabel         = ci == 1     ? L"z\;[10^9\,\mathrm{cm}]" : "",
        xticklabelsvisible = ri == nrows,
        yticklabelsvisible = ci == 1,
        title          = ri == 1 ? col_titles[ci] : "")
end

θ = range(0, π/2, 200)

for (ci, (fname, t_snap)) in enumerate(zip(snap_files, snap_times))
    U, meta, _ = load_snap(fname)
    nr, nz = meta.nr, meta.nz
    dr, dz = meta.dr, meta.dz

    r = [(meta.r_min + (i - 0.5)*dr) / 1e9 for i in 1:nr]
    z = [(meta.z_min + (j - 0.5)*dz) / 1e9 for j in 1:nz]

    rho2d = U[1, :, :]
    T2d   = temp_map(U) ./ 1e9
    XNi2d = xni_map(U)
    Be2d  = bernoulli_map(U, meta)

    fields = [log10.(max.(rho2d, 1e-10)), T2d, XNi2d]

    for (ri, (field, cmap, (vmin, vmax))) in enumerate(zip(fields, cmaps, vlims))
        ax = axes[ri, ci]
        hm = heatmap!(ax, r, z, field; colormap=cmap, colorrange=(vmin, vmax))

        # Colorbar to the right of each panel (only last column to avoid clutter)
        # Place colorbar outside the rightmost column
        if ci == ncols
            Colorbar(fig[ri, ncols+1], hm; label=row_titles[ri], labelsize=9)
        end

        # Be=0 contour (bound/unbound boundary)
        contour!(ax, r, z, Be2d; levels=[0.0], color=:white, linewidth=1.5)

        # He and O core quarter-circle arcs
        for (R_cm, ls) in [(2e10, :dash), (1e10, :dot)]
            R_u = R_cm / 1e9
            lines!(ax, R_u .* cos.(θ), R_u .* sin.(θ);
                   color=(:cyan, 0.6), linestyle=ls, linewidth=0.8)
        end

        # Panel label
        lbl = string("(", Char('a' + (ci-1) + ncols*(ri-1)), ")")
        text!(ax, 0.03, 0.97; text=lbl, space=:relative,
              align=(:left, :top), fontsize=9, font=:bold, color=:white)
    end
end

colgap!(fig.layout, 4)
rowgap!(fig.layout, 4)

save(FIG_OUT, fig)
@printf("Saved: %s\n", FIG_OUT)
