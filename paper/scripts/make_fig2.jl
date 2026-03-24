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
    rho  = U[1, :, :]
    xi_O = U[6, :, :] ./ (rho .+ 1e-40)
    xi_Si = U[7, :, :] ./ (rho .+ 1e-40)
    XNi  = max.(1.0 .- xi_O .- xi_Si, 0.0)
    return XNi
end

"""Recover temperature from conserved state using Stage 1 EOS."""
function temp_map(U)
    nr, nz = size(U, 2), size(U, 3)
    T2d = zeros(nr, nz)
    for j in 1:nz, i in 1:nr
        rho   = U[1, i, j]
        rhoe  = U[5, i, j]   # v=0 for IC, otherwise subtract KE
        xi_O  = U[6, i, j] / (rho + 1e-40)
        xi_Si = U[7, i, j] / (rho + 1e-40)
        T2d[i, j] = temperature_from_energy(rho, rhoe, xi_O, xi_Si)
    end
    return T2d
end

"""Compute Bernoulli parameter map (no gravity for now; TODO: include phi)."""
function bernoulli_map(U, meta)
    rho   = U[1, :, :]
    vr    = U[2, :, :] ./ (rho .+ 1e-40)
    vz    = U[3, :, :] ./ (rho .+ 1e-40)
    vphi  = U[4, :, :] ./ (rho .+ 1e-40)
    E     = U[5, :, :]
    ke    = 0.5 .* (vr.^2 .+ vz.^2 .+ vphi.^2)
    eps   = E ./ (rho .+ 1e-40) .- ke

    # Approximate P from internal energy (Stage 1 EOS not vectorized here;
    # use ideal-gas P ≈ (gamma-1)*rho*eps for a rough Be=0 contour)
    gamma_eff_approx = 4.0/3.0   # radiation-dominated limit
    P = (gamma_eff_approx - 1.0) .* rho .* eps

    Be = ke .+ eps .+ P ./ (rho .+ 1e-40)
    return Be
end

# ---------------------------------------------------------------------------
# Load snapshots
# ---------------------------------------------------------------------------

@printf("Loading rotating PISN snapshots from %s\n", SNAP_DIR)
snaps = list_snaps(SNAP_DIR)
isempty(snaps) && error("No snapshots in $SNAP_DIR — run the simulation first.")

t_targets = [-5.0, 0.0, 30.0]
labels_t  = ["-5", "0", "30"]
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
fig, axes = plt.subplots(nrows, ncols; figsize=(14, 10), constrained_layout=true)

row_titles = [raw"$\log_{10}(\rho\;[\mathrm{g\,cm^{-3}}])$",
              raw"$T\;[10^9\,\mathrm{K}]$",
              raw"$X_{\rm Ni}$"]
col_titles = ["Pre-bounce  (\$t = -5\$ s)",
              "Max compression (\$t = 0\$ s)",
              "Expansion (\$t = 30\$ s)"]

cmaps     = ["inferno", "plasma", "viridis"]
vlims     = [(-3.0, 8.0), (0.0, 5.0), (0.0, 1.0)]

for (ci, (fname, t_snap)) in enumerate(zip(snap_files, snap_times))
    U, meta, _ = load_snap(fname)
    nr, nz = meta.nr, meta.nz
    dr, dz = meta.dr, meta.dz

    r = [(meta.r_min + (i - 0.5)*dr) / 1e9 for i in 1:nr]  # in units of 10^9 cm
    z = [(meta.z_min + (j - 0.5)*dz) / 1e9 for j in 1:nz]

    rho2d = U[1, :, :]
    T2d   = temp_map(U) ./ 1e9       # in units of 10^9 K
    XNi2d = xni_map(U)
    Be2d  = bernoulli_map(U, meta)

    fields = [log10.(max.(rho2d, 1e-10)), T2d, XNi2d]

    for (ri, (field, cmap, (vmin, vmax))) in enumerate(zip(fields, cmaps, vlims))
        ax = axes[ri, ci]
        im = ax.pcolormesh(np.array(r), np.array(z), np.array(field)';
                           cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
        fig.colorbar(im; ax=ax, label=row_titles[ri], pad=0.01, shrink=0.9)

        # Be=0 contour (bound/unbound boundary)
        ax.contour(np.array(r), np.array(z), np.array(Be2d)';
                   levels=[0.0], colors=["white"], linewidths=[1.5], linestyles=["--"])

        # He and O core circles
        for (R_cm, ls) in [(2e10, "--"), (1e10, ":")]
            R_u = R_cm / 1e9
            th  = np.linspace(0, np.pi/2, 200)
            ax.plot(R_u .* np.cos(th), R_u .* np.sin(th);
                    color="cyan", linestyle=ls, linewidth=0.8, alpha=0.6)
        end

        ax.set_aspect("equal")
        if ri == nrows
            ax.set_xlabel(raw"$r\;[10^9\,\mathrm{cm}]$", fontsize=9)
        else
            ax.set_xticklabels([])
        end
        if ci == 1
            ax.set_ylabel(raw"$z\;[10^9\,\mathrm{cm}]$", fontsize=9)
        else
            ax.set_yticklabels([])
        end
        if ri == 1
            ax.set_title(col_titles[ci], fontsize=10)
        end

        # Panel label
        lbl = string(Char('a' + (ci-1) + ncols*(ri-1)))
        ax.text(0.03, 0.97, "($lbl)"; transform=ax.transAxes, fontsize=9,
                verticalalignment="top", color="white", fontweight="bold")
    end
end

plt.savefig(FIG_OUT; bbox_inches="tight", dpi=200)
@printf("Saved: %s\n", FIG_OUT)
plt.close(fig)
