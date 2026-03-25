# SSP-RK3 time integrator (Shu-Osher form).
#
# Three-stage scheme (Shu & Osher 1988):
#   U⁽¹⁾ = Uⁿ + Δt L(Uⁿ)
#   U⁽²⁾ = (3/4) Uⁿ + (1/4) U⁽¹⁾ + (1/4) Δt L(U⁽¹⁾)
#   Uⁿ⁺¹ = (1/3) Uⁿ + (2/3) U⁽²⁾ + (2/3) Δt L(U⁽²⁾)
#
# At each stage: fill ghosts → update_primitives → compute RHS
#                → (gravity source) → update → apply floors.
#
# Operator splitting:
#   Gravity: evaluated from Uⁿ (frozen during RK sub-stages) and added
#            as a source term at each sub-stage.
#   Burning: applied once after the full RK3 step (Godunov splitting).
#
# The CFL condition for SSP-RK3 is CFL ≤ 1 (we use 0.5 for safety).

"""
    BoundaryKind

Enum for boundary condition types at each face.
"""
@enum BoundaryKind begin
    BC_AXIS        # r = 0 axis (reflecting, v_r → -v_r, v_φ → -v_φ)
    BC_OUTFLOW     # zero-gradient extrapolation
    BC_REFLECT_Z   # equatorial plane (z = 0, reflecting, v_z → -v_z)
end

"""
    BoundarySpec

Boundary conditions for the four faces of the 2D cylindrical domain.
"""
struct BoundarySpec
    r_left  :: BoundaryKind   # r = 0  (should be BC_AXIS for axis problems)
    r_right :: BoundaryKind   # r = r_max
    z_bot   :: BoundaryKind   # z = z_min
    z_top   :: BoundaryKind   # z = z_max
end

BoundarySpec() = BoundarySpec(BC_AXIS, BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW)

"""
    fill_ghosts!(U, grid, bc)

Fill ghost cells on all four faces according to `bc`.
"""
function fill_ghosts!(U::AbstractArray{T,3}, grid::CylGrid{T},
                      bc::BoundarySpec) where {T}
    backend = KA.get_backend(U)
    nr, nz = grid.nr, grid.nz
    ng = NG
    nr_g = nr + 2*ng
    nz_g = nz + 2*ng

    # r = 0 (left) ghost
    if bc.r_left == BC_AXIS
        _ghost_r_axis_ka!(backend, _WG2)(U, nr, ng; ndrange=(ng, nz_g))
    else  # outflow
        _ghost_r_left_outflow_ka!(backend, _WG2)(U, ng; ndrange=(ng, nz_g))
    end
    KA.synchronize(backend)

    # r = r_max (right) ghost
    _ghost_r_outflow_ka!(backend, _WG2)(U, nr, ng; ndrange=(ng, nz_g))
    KA.synchronize(backend)

    # z bottom ghost
    if bc.z_bot == BC_REFLECT_Z
        _ghost_z_equator_reflect_ka!(backend, _WG2)(U, ng; ndrange=(nr_g, ng))
    else
        _ghost_z_bot_outflow_ka!(backend, _WG2)(U, ng; ndrange=(nr_g, ng))
    end
    KA.synchronize(backend)

    # z top ghost
    _ghost_z_top_outflow_ka!(backend, _WG2)(U, nz, ng; ndrange=(nr_g, ng))
    KA.synchronize(backend)
    return nothing
end

# Left outflow BC (for non-axis problems)
@kernel function _ghost_r_left_outflow_ka!(U, @Const(ng))
    k, j = @index(Global, NTuple)
    @inbounds for q in 1:7
        U[q, k, j] = U[q, ng+1, j]
    end
end

"""
    rk3_step!(U, U1, U2, dU, Fr, Fz, W, grid, bc, dt, gamma;
               bp=nothing, grav=nothing, rho_floor, P_floor) → nothing

Perform one SSP-RK3 timestep in-place.
- `W`    : primitive variable buffer (NQW×nr_g×nz_g); updated at each stage.
- `bp`          : `BurningParams` (or `nothing` to skip burning).
- `grav`        : `GravityState` (or `nothing` to skip gravity).
                  Gravity is evaluated from `U` at the start of the step and held
                  frozen across all three sub-stages.
- `update_grav` : If `false`, skip `update_gravity!` (use pre-filled grav arrays as-is).
                  Useful for frozen external gravity fields (e.g. RT instability tests).
U is updated; U1, U2, dU, Fr, Fz, W are work buffers.
"""
function rk3_step!(U::AbstractArray{T,3},
                   U1::AbstractArray{T,3},
                   U2::AbstractArray{T,3},
                   dU::AbstractArray{T,3},
                   Fr::AbstractArray{T,3},
                   Fz::AbstractArray{T,3},
                   W::AbstractArray{T,3},
                   grid::CylGrid{T},
                   bc::BoundarySpec,
                   dt::T,
                   gamma::T=grid.gamma;
                   bp=nothing,
                   grav=nothing,
                   update_grav::Bool=true,
                   rho_floor::T=T(1e-30),
                   P_floor::T=T(1e-40)) where {T}

    backend = KA.get_backend(U)
    nr, nz = grid.nr, grid.nz
    ng = NG
    nr_g = nr + 2*ng
    nz_g = nz + 2*ng

    # Gravity: update once from Uⁿ (frozen during RK sub-stages)
    if grav !== nothing && update_grav
        update_gravity!(grav, U, grid)
    end

    # --- Stage 1: U1 = U + dt * L(U) ---
    fill_ghosts!(U, grid, bc)
    update_primitives!(W, U, grid)
    compute_rhs!(dU, U, W, Fr, Fz, grid, gamma)
    if grav !== nothing
        apply_gravity_source!(dU, U, grav, grid)
    end
    @. U1 = U + dt * dU
    _apply_floors_ka!(backend, _WG2)(U1, rho_floor, P_floor, gamma;
                                     ndrange=(nr_g, nz_g))
    KA.synchronize(backend)

    # --- Stage 2: U2 = (3/4) U + (1/4) U1 + (1/4) dt * L(U1) ---
    fill_ghosts!(U1, grid, bc)
    update_primitives!(W, U1, grid)
    compute_rhs!(dU, U1, W, Fr, Fz, grid, gamma)
    if grav !== nothing
        apply_gravity_source!(dU, U1, grav, grid)
    end
    @. U2 = T(3)/T(4) * U + T(1)/T(4) * U1 + T(1)/T(4) * dt * dU
    _apply_floors_ka!(backend, _WG2)(U2, rho_floor, P_floor, gamma;
                                     ndrange=(nr_g, nz_g))
    KA.synchronize(backend)

    # --- Stage 3: U = (1/3) U + (2/3) U2 + (2/3) dt * L(U2) ---
    fill_ghosts!(U2, grid, bc)
    update_primitives!(W, U2, grid)
    compute_rhs!(dU, U2, W, Fr, Fz, grid, gamma)
    if grav !== nothing
        apply_gravity_source!(dU, U2, grav, grid)
    end
    @. U = T(1)/T(3) * U + T(2)/T(3) * U2 + T(2)/T(3) * dt * dU
    _apply_floors_ka!(backend, _WG2)(U, rho_floor, P_floor, gamma;
                                     ndrange=(nr_g, nz_g))
    KA.synchronize(backend)

    # --- Burning: operator split after full RK3 step ---
    if bp !== nothing
        fill_ghosts!(U, grid, bc)
        update_primitives!(W, U, grid)   # refresh W with post-hydro state
        burn_step!(U, W, grid, dt, bp)
    end

    return nothing
end

# ---------------------------------------------------------------------------
# Allocate work buffers matching U on the same backend

"""
    allocate_work_buffers(U) → (U1, U2, dU, Fr, Fz, W)

Allocate 6 work buffers matching the shape and backend of U.
- Fr has size (NQ, nr+2NG+1, nz+2NG): one extra r-interface per column.
- Fz has size (NQ, nr+2NG, nz+2NG+1): one extra z-interface per row.
- W  has size (NQW, nr+2NG, nz+2NG): primitive variable cache.
"""
function allocate_work_buffers(U::AbstractArray{T,3}) where {T}
    s = size(U)
    U1 = similar(U)
    U2 = similar(U)
    dU = similar(U)
    Fr = similar(U, T, s[1], s[2]+1, s[3])   # extra r-interface
    Fz = similar(U, T, s[1], s[2],   s[3]+1) # extra z-interface
    W  = allocate_primitives(U)               # NQW × nr_g × nz_g
    fill!(U1, zero(T));  fill!(U2, zero(T))
    fill!(dU, zero(T));  fill!(Fr, zero(T));  fill!(Fz, zero(T))
    return U1, U2, dU, Fr, Fz, W
end

# ---------------------------------------------------------------------------
# Evolve for N steps or until t_end

"""
    evolve!(U, grid, bc, t_end;
            cfl=0.5, gamma=5/3,
            bp=nothing, grav=nothing,
            output_every=0,
            output_fn=nothing,
            rho_floor=1e-30, P_floor=1e-40) → t_final

Evolve U from t=0 to t=t_end using SSP-RK3 with adaptive CFL timestepping.
If `bp` is a `BurningParams`, operator-split nuclear burning is applied each step.
If `grav` is a `GravityState`, monopole+multipole self-gravity is applied each step.
If `update_grav=false`, the grav arrays are used as-is each step (frozen external gravity).
If output_every > 0, calls output_fn(U, t, step) every output_every steps.
Returns the time reached.
"""
function evolve!(U::AbstractArray{T,3},
                 grid::CylGrid{T},
                 bc::BoundarySpec,
                 t_end::T;
                 cfl::T=T(0.5),
                 gamma::T=grid.gamma,
                 bp=nothing,
                 grav=nothing,
                 update_grav::Bool=true,
                 output_every::Int=0,
                 output_fn=nothing,
                 rho_floor::T=T(1e-30),
                 P_floor::T=T(1e-40)) where {T}

    U1, U2, dU, Fr, Fz, W = allocate_work_buffers(U)
    t   = zero(T)
    step = 0

    if output_every > 0 && output_fn !== nothing
        output_fn(U, t, step)
    end

    while t < t_end
        dt = cfl_dt(U, grid, cfl; gamma=gamma)
        dt = min(dt, t_end - t)
        rk3_step!(U, U1, U2, dU, Fr, Fz, W, grid, bc, dt, gamma;
                  bp=bp, grav=grav, update_grav=update_grav,
                  rho_floor=rho_floor, P_floor=P_floor)
        t    += dt
        step += 1

        if output_every > 0 && step % output_every == 0 && output_fn !== nothing
            output_fn(U, t, step)
        end
    end
    return t
end
