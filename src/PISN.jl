"""
    PISN — 2D Pair-Instability Supernovae with Rotation

Simulate pair-instability supernovae of rapidly rotating massive stars in 2D
axisymmetric (r, z) cylindrical geometry using WENO5-Z finite volume with
characteristic reconstruction.

Primary science goal: Determine whether rapid rotation produces asymmetric
explosions with equatorial fallback and black holes in the pair-instability mass
gap (~50–130 M☉), addressing LIGO/Virgo detection of GW190521.

Development: Apple M3 Max (Metal backend).
Production:  NVIDIA A100 (CUDA backend).
Framework:   KernelAbstractions.jl (CPU/GPU portable).

Reference: CLAUDE_PISN.md
"""
module PISN

using KernelAbstractions
using StaticArrays
using Adapt

import KernelAbstractions as KA

# ---------------------------------------------------------------------------
# Exports

export CylGrid, NG, NQ
export BoundarySpec, BoundaryKind, BC_AXIS, BC_OUTFLOW, BC_REFLECT_Z
export GravityState, update_gravity!, apply_gravity_source!

# Primitives
export NQW, cons_to_prim_scalar, update_primitives!, allocate_primitives

# Nuclear burning
export BurningParams, burn_cell, burn_step!, burning_diagnostics

# EOS
export KB, MP, ARAD, TME, GNEWT, CLIGHT
export mean_mol_weight, pair_fraction, pressure, internal_energy_density
export sound_speed_sq, sound_speed, gamma_eff, temperature_from_energy
export cons_to_prim, prim_to_cons
export ideal_prim_to_cons, ideal_cons_to_prim, ideal_sound_speed

# WENO5-Z
export WENO_EPS
export wenoz_weights, weno5z_left, weno5z_right, weno5z_reconstruct
export linrec5_left, linrec5_right

# Characteristic reconstruction
export roe_average_cs, project_to_char, project_from_char

# Riemann solvers
export hllc_flux_r, hllc_flux_z
export ideal_hllc_flux_r, ideal_hllc_flux_z

# Geometry and grid
export array_size, interior_range, geom_source, cfl_dt, apply_floors!

# GPU kernels
export _WG2, compute_rhs!
export _ghost_r_axis_ka!, _ghost_r_outflow_ka!
export _ghost_z_top_outflow_ka!, _ghost_z_bot_outflow_ka!, _ghost_z_equator_reflect_ka!
export _flux_r_ka!, _flux_z_ka!, _rhs_ka!, _apply_floors_ka!

# Time integration
export fill_ghosts!, rk3_step!, allocate_work_buffers, evolve!

# Initial conditions
export sod_r_ic, sod_z_ic, sedov_ic, rt_ic, rotating_polytrope_ic
export smooth_advect_ic, smooth_advect_exact
export pisn_analytic_ic, detonation_z_ic

# I/O and diagnostics
export snapshot_filename, write_snapshot, read_snapshot, diagnostics
export explosion_diagnostics

# ---------------------------------------------------------------------------
# Source files (order matters: dependencies first)

include("eos.jl")
include("weno5z.jl")
include("characteristic.jl")
include("riemann.jl")
include("geometry.jl")
include("primitives.jl")
include("nuclear_burning.jl")
include("gpu_kernels.jl")
include("rk3.jl")
include("initial_conditions.jl")
include("io.jl")
include("gravity.jl")

end # module PISN
