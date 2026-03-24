# Characteristic reconstruction for 2D cylindrical Euler equations.
#
# The eigensystem is 4×4 for the hydro subsystem W = (ρ, v_n, v_t, P)
# where v_n is the velocity normal to the interface.
#
# Eigenvalues:  λ = (v_n - cs, v_n, v_n, v_n + cs)
#
# Right eigenvectors R (columns, Roe-average state):
#   R[:,1] = [1,   -cs/ρ, 0,  cs²]   acoustic -
#   R[:,2] = [1,    0,    0,  0  ]   entropy
#   R[:,3] = [0,    0,    1,  0  ]   shear (tangential velocity)
#   R[:,4] = [1,    cs/ρ, 0,  cs²]   acoustic +
#
# Left eigenvectors L = R⁻¹ (rows):
#   L[1,:] = [0,      -ρ/(2cs),  0,   1/(2cs²)]   acoustic -
#   L[2,:] = [1,       0,        0,  -1/cs²   ]   entropy
#   L[3,:] = [0,       0,        1,   0        ]   shear
#   L[4,:] = [0,       ρ/(2cs),  0,   1/(2cs²) ]   acoustic +
#
# v_φ, ξ_O, ξ_Si are additional contact fields advected at the entropy wave speed.
#
# Procedure (Titarev & Toro 2004, Balsara 2004):
#   1. Compute Roe-average (ρ̃, ṽ_n, ṽ_t, c̃_s) at the interface.
#   2. For each cell k in the stencil, project primitive deviation ΔW_k = W_k - W_avg
#      onto characteristic space: W̃_k = L ΔW_k.
#   3. Apply WENO5-Z independently per characteristic field.
#   4. Project back: ΔW_L/R = R W̃_L/R.
#   5. Recover: W_L/R = W_avg + ΔW_L/R.
#
# Reference: CLAUDE_PISN.md §1.2–1.3.

# ---------------------------------------------------------------------------
# Roe averages at an interface (simple arithmetic mean is sufficient for
# the projection matrix; full Roe average would weight by √ρ).

"""
    roe_average(wL, wR) → (ρ̃, ṽ_n, ṽ_t, P̃, c̃_s)

Arithmetic-mean Roe state at the interface between left (wL) and right (wR)
primitive states. wL/wR are (ρ, v_n, v_t, P).
Sound speed is computed from the ideal-gas formula; for Stage 1 EOS,
pass cs_L and cs_R separately and use the mean.
"""
@inline function roe_average_cs(cs_L::T, cs_R::T,
                                 rho_L::T, rho_R::T) where {T}
    # Roe-averaged density (geometric mean of densities)
    sqL  = sqrt(rho_L)
    sqR  = sqrt(rho_R)
    rho_roe = sqL * sqR
    # Roe-averaged sound speed: use arithmetic mean of cs² for simplicity
    cs_roe = sqrt(T(0.5) * (cs_L^2 + cs_R^2))
    return rho_roe, cs_roe
end

# ---------------------------------------------------------------------------
# Projection to characteristic variables (4×4 hydro subsystem)

"""
    project_to_char(drho, dvn, dvt, dP, rho, cs) → (w1, w2, w3, w4)

Project primitive deviation (δρ, δv_n, δv_t, δP) onto characteristic fields
using left eigenvectors L of the 4×4 hydro subsystem at Roe state (ρ, cs).

Returns characteristic amplitudes (w_acoustic-, w_entropy, w_shear, w_acoustic+).
"""
@inline function project_to_char(drho::T, dvn::T, dvt::T, dP::T,
                                  rho::T, cs::T) where {T}
    inv_cs2 = one(T) / cs^2
    half_rho_cs = rho / (2*cs)

    w1 = -half_rho_cs * dvn + T(0.5) * inv_cs2 * dP     # acoustic -
    w2 =  drho - inv_cs2 * dP                             # entropy
    w3 =  dvt                                              # shear
    w4 =  half_rho_cs * dvn + T(0.5) * inv_cs2 * dP      # acoustic +
    return w1, w2, w3, w4
end

"""
    project_from_char(w1, w2, w3, w4, rho, cs) → (δρ, δv_n, δv_t, δP)

Project characteristic amplitudes back to primitive deviations using
right eigenvectors R.
"""
@inline function project_from_char(w1::T, w2::T, w3::T, w4::T,
                                    rho::T, cs::T) where {T}
    cs_over_rho = cs / rho
    drho = w1 + w2 + w4
    dvn  = cs_over_rho * (-w1 + w4)
    dvt  = w3
    dP   = cs^2 * (w1 + w4)
    return drho, dvn, dvt, dP
end

# ---------------------------------------------------------------------------
# Characteristic WENO5-Z reconstruction in r-direction
#
# Stencil: cells at i-2..i+3 (for the i+1/2 interface).
# W[:,k] = (ρ, v_r, v_z, P, v_φ, ξ_O, ξ_Si) at stencil position k.
# Returns (W_L, W_R) at the i+1/2 interface.

"""
    char_weno5z_r(W, i) → (WL, WR)

Characteristic WENO5-Z reconstruction at interface i+1/2 in the r-direction.
W is an AbstractArray of size (7, n) where rows are (ρ, v_r, v_z, P, v_φ, ξ_O, ξ_Si).
Requires stencil cells i-2..i+3.

Returns WL and WR as 7-tuples (ρ, v_r, v_z, P, v_φ, ξ_O, ξ_Si).
"""
function char_weno5z_r(W::AbstractMatrix{T}, i::Int) where {T}
    # Normal velocity in r-direction is v_r (index 2)
    # Tangential velocity for the 4×4 system is v_z (index 3)
    # Additional contact fields: v_φ (index 5), ξ_O (index 6), ξ_Si (index 7)

    # Interface Roe state from cells i and i+1
    rho_L = W[1, i];   rho_R = W[1, i+1]
    cs_L  = sqrt(W[4, i]   * T(5)/T(3) / rho_L)   # ideal-gas placeholder;
    cs_R  = sqrt(W[4, i+1] * T(5)/T(3) / rho_R)    # caller should pass actual cs

    rho_roe, cs_roe = roe_average_cs(cs_L, cs_R, rho_L, rho_R)

    # Reference state at cell i (cell average for the stencil center)
    rho0 = W[1, i];  vn0 = W[2, i];  vt0 = W[3, i];  P0 = W[4, i]

    # Project 6-cell stencil (i-2..i+3) to characteristic space
    # and apply WENO5-Z per field
    local w1arr = MVector{6,T}(undef)
    local w2arr = MVector{6,T}(undef)
    local w3arr = MVector{6,T}(undef)
    local w4arr = MVector{6,T}(undef)
    local w5arr = MVector{6,T}(undef)   # v_φ contact field
    local w6arr = MVector{6,T}(undef)   # ξ_O contact field
    local w7arr = MVector{6,T}(undef)   # ξ_Si contact field

    for (k, idx) in enumerate(i-2:i+3)
        drho = W[1, idx] - rho0
        dvn  = W[2, idx] - vn0
        dvt  = W[3, idx] - vt0
        dP   = W[4, idx] - P0
        w1, w2, w3, w4 = project_to_char(drho, dvn, dvt, dP, rho_roe, cs_roe)
        w1arr[k] = w1;  w2arr[k] = w2;  w3arr[k] = w3;  w4arr[k] = w4
        w5arr[k] = W[5, idx]   # v_φ reconstructed directly (contact field)
        w6arr[k] = W[6, idx]   # ξ_O
        w7arr[k] = W[7, idx]   # ξ_Si
    end

    # WENO5-Z per characteristic field (stencil offset: left is k=3, right is k=4)
    w1L = weno5z_left( w1arr[1], w1arr[2], w1arr[3], w1arr[4], w1arr[5])
    w1R = weno5z_right(w1arr[2], w1arr[3], w1arr[4], w1arr[5], w1arr[6])
    w2L = weno5z_left( w2arr[1], w2arr[2], w2arr[3], w2arr[4], w2arr[5])
    w2R = weno5z_right(w2arr[2], w2arr[3], w2arr[4], w2arr[5], w2arr[6])
    w3L = weno5z_left( w3arr[1], w3arr[2], w3arr[3], w3arr[4], w3arr[5])
    w3R = weno5z_right(w3arr[2], w3arr[3], w3arr[4], w3arr[5], w3arr[6])
    w4L = weno5z_left( w4arr[1], w4arr[2], w4arr[3], w4arr[4], w4arr[5])
    w4R = weno5z_right(w4arr[2], w4arr[3], w4arr[4], w4arr[5], w4arr[6])

    # Additional contact fields
    vphiL = weno5z_left( w5arr[1], w5arr[2], w5arr[3], w5arr[4], w5arr[5])
    vphiR = weno5z_right(w5arr[2], w5arr[3], w5arr[4], w5arr[5], w5arr[6])
    xiOL  = weno5z_left( w6arr[1], w6arr[2], w6arr[3], w6arr[4], w6arr[5])
    xiOR  = weno5z_right(w6arr[2], w6arr[3], w6arr[4], w6arr[5], w6arr[6])
    xiSiL = weno5z_left( w7arr[1], w7arr[2], w7arr[3], w7arr[4], w7arr[5])
    xiSiR = weno5z_right(w7arr[2], w7arr[3], w7arr[4], w7arr[5], w7arr[6])

    # Project back to primitive deviations
    drhoL, dvnL, dvtL, dPL = project_from_char(w1L, w2L, w3L, w4L, rho_roe, cs_roe)
    drhoR, dvnR, dvtR, dPR = project_from_char(w1R, w2R, w3R, w4R, rho_roe, cs_roe)

    # Reconstruct full primitive state (add back reference state)
    WL = (rho0 + drhoL, vn0 + dvnL, vt0 + dvtL, P0 + dPL, vphiL, xiOL,  xiSiL)
    WR = (rho0 + drhoR, vn0 + dvnR, vt0 + dvtR, P0 + dPR, vphiR, xiOR,  xiSiR)
    return WL, WR
end

# ---------------------------------------------------------------------------
# Characteristic WENO5-Z for z-direction (roles of v_r and v_z swapped)
# Same code structure; the normal velocity is v_z (index 3), tangential is v_r (index 2).

"""
    char_weno5z_z(W, j) → (WL, WR)

Characteristic WENO5-Z reconstruction at interface j+1/2 in the z-direction.
W is an AbstractMatrix of size (7, n) where columns are (ρ, v_r, v_z, P, v_φ, ξ_O, ξ_Si).
Normal velocity in z-direction is v_z (index 3), tangential is v_r (index 2).
"""
function char_weno5z_z(W::AbstractMatrix{T}, j::Int) where {T}
    rho_L = W[1, j];   rho_R = W[1, j+1]
    cs_L  = sqrt(W[4, j]   * T(5)/T(3) / rho_L)
    cs_R  = sqrt(W[4, j+1] * T(5)/T(3) / rho_R)
    rho_roe, cs_roe = roe_average_cs(cs_L, cs_R, rho_L, rho_R)

    rho0 = W[1, j];  vn0 = W[3, j];  vt0 = W[2, j];  P0 = W[4, j]

    local w1arr = MVector{6,T}(undef)
    local w2arr = MVector{6,T}(undef)
    local w3arr = MVector{6,T}(undef)
    local w4arr = MVector{6,T}(undef)
    local w5arr = MVector{6,T}(undef)
    local w6arr = MVector{6,T}(undef)
    local w7arr = MVector{6,T}(undef)

    for (k, idx) in enumerate(j-2:j+3)
        drho = W[1, idx] - rho0
        dvn  = W[3, idx] - vn0    # normal = v_z
        dvt  = W[2, idx] - vt0    # tangential = v_r
        dP   = W[4, idx] - P0
        w1, w2, w3, w4 = project_to_char(drho, dvn, dvt, dP, rho_roe, cs_roe)
        w1arr[k] = w1;  w2arr[k] = w2;  w3arr[k] = w3;  w4arr[k] = w4
        w5arr[k] = W[5, idx]
        w6arr[k] = W[6, idx]
        w7arr[k] = W[7, idx]
    end

    w1L = weno5z_left( w1arr[1], w1arr[2], w1arr[3], w1arr[4], w1arr[5])
    w1R = weno5z_right(w1arr[2], w1arr[3], w1arr[4], w1arr[5], w1arr[6])
    w2L = weno5z_left( w2arr[1], w2arr[2], w2arr[3], w2arr[4], w2arr[5])
    w2R = weno5z_right(w2arr[2], w2arr[3], w2arr[4], w2arr[5], w2arr[6])
    w3L = weno5z_left( w3arr[1], w3arr[2], w3arr[3], w3arr[4], w3arr[5])
    w3R = weno5z_right(w3arr[2], w3arr[3], w3arr[4], w3arr[5], w3arr[6])
    w4L = weno5z_left( w4arr[1], w4arr[2], w4arr[3], w4arr[4], w4arr[5])
    w4R = weno5z_right(w4arr[2], w4arr[3], w4arr[4], w4arr[5], w4arr[6])

    vphiL = weno5z_left( w5arr[1], w5arr[2], w5arr[3], w5arr[4], w5arr[5])
    vphiR = weno5z_right(w5arr[2], w5arr[3], w5arr[4], w5arr[5], w5arr[6])
    xiOL  = weno5z_left( w6arr[1], w6arr[2], w6arr[3], w6arr[4], w6arr[5])
    xiOR  = weno5z_right(w6arr[2], w6arr[3], w6arr[4], w6arr[5], w6arr[6])
    xiSiL = weno5z_left( w7arr[1], w7arr[2], w7arr[3], w7arr[4], w7arr[5])
    xiSiR = weno5z_right(w7arr[2], w7arr[3], w7arr[4], w7arr[5], w7arr[6])

    drhoL, dvnL, dvtL, dPL = project_from_char(w1L, w2L, w3L, w4L, rho_roe, cs_roe)
    drhoR, dvnR, dvtR, dPR = project_from_char(w1R, w2R, w3R, w4R, rho_roe, cs_roe)

    # Note: v_r is tangential (dvt), v_z is normal (dvn)
    WL = (rho0 + drhoL, vt0 + dvtL, vn0 + dvnL, P0 + dPL, vphiL, xiOL,  xiSiL)
    WR = (rho0 + drhoR, vt0 + dvtR, vn0 + dvnR, P0 + dPR, vphiR, xiOR,  xiSiR)
    return WL, WR
end
