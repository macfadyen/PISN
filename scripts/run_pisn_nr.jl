#!/usr/bin/env julia
# run_pisn_nr.jl — Non-rotating 2D PISN run script (Phase 3 baseline)
#
# Simulates the collapse, bounce, and explosive nuclear burning of a
# non-rotating He-core progenitor at the onset of the pair instability,
# using an analytic n=3 Lane-Emden initial condition (pisn_analytic_ic).
#
# Usage:
#   julia --project=. scripts/run_pisn_nr.jl [key=value ...]
#
# Options (all keyword=value):
#   nr=128          interior cells in r     (default 128)
#   nz=128          interior cells in z     (default 128)
#   dr=1.5625e9     cell size [cm]          (default → r_max ≈ 2e11 cm)
#   t_end=100.0     end time [s]            (default 100)
#   cfl=0.4         CFL number              (default 0.4)
#   snap_every=100  write snapshot every N steps (default 100)
#   outdir=...      output directory        (default data/snapshots/run_nr)
#   M_He=1.6e35     He-core mass [g]        (default 1.6e35 ≈ 80 M☉)
#   R_He=2e10       He-core radius [cm]     (default 2e10)
#   T_c=2e9         central temperature [K] (default 2e9, pair onset)
#   delta_rho=1e-3  RT seed amplitude       (default 1e-3)
#   half_plane=true use z≥0 half-plane      (default true)
#
# Physics:
#   Stage 1 pair EOS  (gas + radiation + e⁺e⁻ pairs; grid.gamma = -1)
#   2-species burning  O → Si → Ni (Arrhenius, operator-split)
#   Self-gravity       monopole + l=0..8 Legendre multipoles
#   WENO5-Z + HLLC     5th-order characteristic reconstruction
#   SSP-RK3            adaptive CFL timestepping

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using PISN
using Printf

# ---------------------------------------------------------------------------
# Argument parsing (key=value pairs from ARGS)

function parse_kwargs(args)
    kw = Dict{String,String}()
    for a in args
        m = match(r"^(\w+)=(.+)$", a)
        m !== nothing && (kw[m.captures[1]] = m.captures[2])
    end
    return kw
end
_get(kw, k, d::T) where T = haskey(kw,k) ? parse(T, kw[k]) : d
_get_s(kw, k, d)           = haskey(kw,k) ? kw[k] : d
_get_b(kw, k, d)           = haskey(kw,k) ? (kw[k] in ("true","1","yes")) : d

kw = parse_kwargs(ARGS)

nr         = _get(kw, "nr",         128)
nz         = _get(kw, "nz",         128)
dr         = _get(kw, "dr",         Float64(1.5625e9))
t_end      = _get(kw, "t_end",      Float64(100.0))
cfl_fac    = _get(kw, "cfl",        Float64(0.4))
snap_every = _get(kw, "snap_every", 100)
outdir     = _get_s(kw, "outdir",   "data/snapshots/run_nr")
M_He       = _get(kw, "M_He",       Float64(1.6e35))
R_He       = _get(kw, "R_He",       Float64(2e10))
T_c        = _get(kw, "T_c",        Float64(2e9))
delta_rho  = _get(kw, "delta_rho",  Float64(1e-3))
half_plane = _get_b(kw, "half_plane", true)

# ---------------------------------------------------------------------------
# Grid
#
# Stage 1 EOS is triggered by gamma < 0 (convention: -1.0).
# Half-plane domain: z ∈ [0, nz*dz]; full domain: z ∈ [-nz/2*dz, nz/2*dz].

z_min = half_plane ? Float64(0) : -Float64(nz) * dr / 2.0

grid = CylGrid(nr, nz, dr, dr;
               r_min=Float64(0), z_min=z_min,
               gamma=Float64(-1))

@printf("Grid: %d × %d  dr = dz = %.3e cm\n", nr, nz, dr)
@printf("      r ∈ [0, %.2e cm]   z ∈ [%.2e, %.2e] cm\n",
        grid.r[nr + NG], grid.z[NG + 1], grid.z[nz + NG])

# ---------------------------------------------------------------------------
# Boundary conditions
#
#   r = 0:       axis  (reflecting: v_r → -v_r, v_φ → -v_φ)
#   r = r_max:   outflow
#   z = 0:       equatorial reflect (half-plane) or outflow (full domain)
#   z = z_max:   outflow

bc_z_bot = half_plane ? BC_REFLECT_Z : BC_OUTFLOW
bc = BoundarySpec(r_inner=BC_AXIS,
                  r_outer=BC_OUTFLOW,
                  z_bot=bc_z_bot,
                  z_top=BC_OUTFLOW)

# ---------------------------------------------------------------------------
# Initial conditions

@printf("\nInitializing n=3 Lane-Emden PISN progenitor...\n")
@printf("  M_He = %.3e g  (%.1f M☉)\n", M_He, M_He / 1.989e33)
@printf("  R_He = %.3e cm\n", R_He)
@printf("  T_c  = %.2e K  (pair instability onset)\n", T_c)
@printf("  δρ   = %.1e  (RT seed perturbation)\n", delta_rho)

U = pisn_analytic_ic(grid;
                     M_He=M_He, R_He=R_He, T_c=T_c,
                     delta_rho=delta_rho)

# ---------------------------------------------------------------------------
# Physics modules

bp   = BurningParams(T=Float64)   # O → Si → Ni, Arrhenius rates
grav = GravityState(grid)         # monopole + l_max=8 multipoles

# Compute initial gravitational potential from the IC
update_gravity!(grav, U, grid)

# ---------------------------------------------------------------------------
# Work buffers (reused across all timesteps to avoid allocations)

U1, U2, dU, Fr, Fz, W = allocate_work_buffers(U)

# Initial diagnostics
ir, iz_r = interior_range(grid)
rho_int = Array(U[1, ir, iz_r])
dV_fac  = half_plane ? 2.0 : 1.0   # ×2 for half-plane → full sphere
M0 = sum(2π .* grid.r[ir]' .* rho_int .* dr^2) * dV_fac

@printf("\nInitial state:\n")
@printf("  Integrated mass = %.3e g  (%.1f M☉)\n", M0, M0 / 1.989e33)
@printf("  Peak density    = %.3e g/cm³\n", maximum(rho_int))

# Output directory
mkpath(outdir)

# ---------------------------------------------------------------------------
# Output callback: called every snap_every steps by evolve!

function output_fn(U, t, step)
    d    = diagnostics(U, grid)
    expl = explosion_diagnostics(U, grid; grav=grav)
    M_tot = d.mass * dV_fac
    @printf("t=%8.3f s  step=%6d  ρ_max=%8.2e  M_ej=%8.2e g  E_exp=%8.2e erg\n",
            t, step, d.rho_max, expl.M_ej, expl.E_exp)
    write_snapshot(U, grid, t, step; outdir=outdir)
end

# Write snapshot of the IC (step=0)
output_fn(U, 0.0, 0)

# ---------------------------------------------------------------------------
# Main evolution loop

@printf("\nEvolving to t = %.1f s  (CFL = %.2f, snapshot every %d steps)\n\n",
        t_end, cfl_fac, snap_every)

t_final = evolve!(U, grid, bc, t_end;
                  cfl         = cfl_fac,
                  bp          = bp,
                  grav        = grav,
                  output_every = snap_every,
                  output_fn   = output_fn,
                  rho_floor   = Float64(1e-6),
                  P_floor     = Float64(1e5))

# ---------------------------------------------------------------------------
# Final summary

d_fin  = diagnostics(U, grid)
expl   = explosion_diagnostics(U, grid; grav=grav)
M_sun  = 1.989e33

@printf("\n=== Final state  t = %.3f s ===\n", t_final)
@printf("  Total mass       = %.3e g   (%.2f M☉)\n", d_fin.mass * dV_fac, d_fin.mass * dV_fac / M_sun)
@printf("  E_kinetic        = %.3e erg\n", d_fin.E_kin * dV_fac)
@printf("  E_internal       = %.3e erg\n", d_fin.E_int * dV_fac)
@printf("  Ejecta M_ej      = %.3e g   (%.2f M☉)\n", expl.M_ej, expl.M_ej / M_sun)
@printf("  Fallback M_fb    = %.3e g   (%.2f M☉)\n", expl.M_fb, expl.M_fb / M_sun)
@printf("  Explosion energy = %.3e erg\n", expl.E_exp)
@printf("  Ni56 mass        = %.3e g   (%.3f M☉)\n", expl.M_Ni, expl.M_Ni / M_sun)
@printf("  Circ. radius     = %.3e cm\n", expl.r_circ)
@printf("\nSnapshots written to: %s/\n", outdir)
