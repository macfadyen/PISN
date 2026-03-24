# HDF5 snapshot output and input for PISN simulations.
#
# Snapshot format: one HDF5 file per snapshot.
# Groups:
#   /header    — scalar attributes (t, step, nr, nz, dr, dz, gamma)
#   /data      — datasets: rho, vr, vz, vphi, P, E, xi_O, xi_Si (interior cells only)
#   /grid      — datasets: r, z  (cell-center coordinates, interior only)
#
# Naming: data/snapshots/snap_{step:06d}.h5

using HDF5

"""
    snapshot_filename(outdir, step) → path

Return the HDF5 snapshot filename for a given step.
"""
function snapshot_filename(outdir::String, step::Int)
    return joinpath(outdir, "snap_$(lpad(step, 6, '0')).h5")
end

"""
    write_snapshot(U, grid, t, step; outdir="data/snapshots", gamma=5/3)

Write a snapshot of the conserved variables to an HDF5 file.
Only interior cells (excluding ghost layers) are written.
Derived fields (v_r, v_z, v_φ, P) are computed and stored alongside U.
"""
function write_snapshot(U::AbstractArray{T,3},
                         grid::CylGrid{T},
                         t::T,
                         step::Int;
                         outdir::String="data/snapshots",
                         gamma::T=grid.gamma) where {T}
    mkpath(outdir)
    fname = snapshot_filename(outdir, step)
    ir, iz = interior_range(grid)
    nr, nz = grid.nr, grid.nz

    # Extract interior conserved variables onto CPU (in case U is on GPU)
    U_cpu = Array(U[:, ir, iz])

    # Derived primitives
    rho  = U_cpu[1, :, :]
    vr   = U_cpu[2, :, :] ./ rho
    vz   = U_cpu[3, :, :] ./ rho
    vphi = U_cpu[4, :, :] ./ rho
    E    = U_cpu[5, :, :]
    rhoe = @. E - T(0.5)*rho*(vr^2 + vz^2 + vphi^2)
    P    = @. (gamma - one(T)) * rhoe
    xi_O  = U_cpu[6, :, :] ./ rho
    xi_Si = U_cpu[7, :, :] ./ rho

    h5open(fname, "w") do fid
        # Header attributes
        attrs(fid)["t"]    = Float64(t)
        attrs(fid)["step"] = step
        attrs(fid)["nr"]   = nr
        attrs(fid)["nz"]   = nz
        attrs(fid)["dr"]   = Float64(grid.dr)
        attrs(fid)["dz"]   = Float64(grid.dz)
        attrs(fid)["r_min"] = Float64(grid.r_min)
        attrs(fid)["z_min"] = Float64(grid.z_min)
        attrs(fid)["gamma"] = Float64(gamma)

        # Grid coordinates
        grp_grid = create_group(fid, "grid")
        grp_grid["r"] = collect(Float64, grid.r[ir])
        grp_grid["z"] = collect(Float64, grid.z[iz])

        # Data fields
        grp = create_group(fid, "data")
        grp["rho"]   = Float64.(rho)
        grp["vr"]    = Float64.(vr)
        grp["vz"]    = Float64.(vz)
        grp["vphi"]  = Float64.(vphi)
        grp["P"]     = Float64.(P)
        grp["E"]     = Float64.(E)
        grp["xi_O"]  = Float64.(xi_O)
        grp["xi_Si"] = Float64.(xi_Si)
    end
    return fname
end

"""
    read_snapshot(fname) → (U, grid_meta, t, step)

Read a snapshot from HDF5. Returns:
- U     : Array{Float64,3} of conserved variables (interior only, size NQ×nr×nz)
- meta  : NamedTuple with grid parameters
- t     : simulation time
- step  : step number
"""
function read_snapshot(fname::String)
    h5open(fname, "r") do fid
        t     = read_attribute(fid, "t")
        step  = read_attribute(fid, "step")
        nr    = read_attribute(fid, "nr")
        nz    = read_attribute(fid, "nz")
        dr    = read_attribute(fid, "dr")
        dz    = read_attribute(fid, "dz")
        r_min = read_attribute(fid, "r_min")
        z_min = read_attribute(fid, "z_min")
        gamma = read_attribute(fid, "gamma")

        rho   = read(fid, "data/rho")
        vr    = read(fid, "data/vr")
        vz    = read(fid, "data/vz")
        vphi  = read(fid, "data/vphi")
        P     = read(fid, "data/P")
        xi_O  = read(fid, "data/xi_O")
        xi_Si = read(fid, "data/xi_Si")

        # Reconstruct conserved variables
        gamma_f = Float64(gamma)
        rhoe = @. P / (gamma_f - 1.0)
        E    = @. rhoe + 0.5*rho*(vr^2 + vz^2 + vphi^2)
        U = zeros(Float64, NQ, nr, nz)
        U[1,:,:] = rho
        U[2,:,:] = rho .* vr
        U[3,:,:] = rho .* vz
        U[4,:,:] = rho .* vphi
        U[5,:,:] = E
        U[6,:,:] = rho .* xi_O
        U[7,:,:] = rho .* xi_Si

        meta = (; nr=nr, nz=nz, dr=dr, dz=dz, r_min=r_min, z_min=z_min, gamma=gamma_f)
        return U, meta, Float64(t), Int(step)
    end
end

# ---------------------------------------------------------------------------
# Diagnostics: global scalar quantities

"""
    diagnostics(U, grid; gamma=5/3) → NamedTuple

Compute global diagnostics from the current state U.
Returns:
- mass         : total mass M = ∫ ρ dV  [g]
- E_kin        : total kinetic energy   [erg]
- E_int        : total internal energy  [erg]
- E_tot        : total energy (no gravity)  [erg]
- J_tot        : total angular momentum J = ∫ ρ v_φ r dV  [g cm²/s]
- rho_max      : maximum density
- P_max        : maximum pressure
"""
function diagnostics(U::AbstractArray{T,3},
                     grid::CylGrid{T};
                     gamma::T=grid.gamma) where {T}
    ir, iz = interior_range(grid)
    U_cpu  = Array(U[:, ir, iz])
    mass   = zero(T)
    E_kin  = zero(T)
    E_int  = zero(T)
    J_tot  = zero(T)
    rho_max = zero(T)
    P_max  = zero(T)

    γm1 = gamma - one(T)

    for (jj, j) in enumerate(iz), (ii, i) in enumerate(ir)
        r     = grid.r[i]
        dV    = 2*T(π) * r * grid.dr * grid.dz    # annular cell volume

        rho   = U_cpu[1, ii, jj]
        vr    = U_cpu[2, ii, jj] / rho
        vz    = U_cpu[3, ii, jj] / rho
        vphi  = U_cpu[4, ii, jj] / rho
        E     = U_cpu[5, ii, jj]
        rhoe  = E - T(0.5)*rho*(vr^2 + vz^2 + vphi^2)
        P     = γm1 * rhoe

        mass  += rho  * dV
        E_kin += T(0.5)*rho*(vr^2 + vz^2 + vphi^2) * dV
        E_int += rhoe * dV
        J_tot += rho * vphi * r * dV
        rho_max = max(rho_max, rho)
        P_max   = max(P_max, P)
    end

    return (; mass, E_kin, E_int, E_tot=E_kin+E_int, J_tot, rho_max, P_max)
end
