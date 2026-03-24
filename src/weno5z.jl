# WENO5-Z scalar reconstruction — Borges et al. (2008), Jiang & Shu (1996).
#
# Pure inline functions, CPU+GPU compatible (no allocations).
# Uses ε = 1e-40 as specified in CLAUDE_PISN.md §1.4.
#
# Interface convention: stencil indices label the interface at i+1/2.
#   weno5z_left  uses cells [i-2, i-1, i, i+1, i+2]
#   weno5z_right uses cells [i-1, i,   i+1, i+2, i+3]
#
# Reference: Borges et al. (2008), Eq. 3.1–3.12.

const WENO_EPS = 1e-40   # CLAUDE_PISN.md §1.4: ε = 10⁻⁴⁰

"""
    wenoz_weights(β0, β1, β2, d0, d1, d2) → (ω0, ω1, ω2)

WENO-Z nonlinear weights (Borges et al. 2008, Eq. 3.12).
The global smoothness indicator τ5 = |β0 - β2| amplifies the higher-order
accuracy compared to WENO-JS.
"""
@inline function wenoz_weights(β0::T, β1::T, β2::T,
                                d0::T, d1::T, d2::T) where {T}
    eps = T(WENO_EPS)
    τ5  = abs(β0 - β2)
    α0  = d0 * (one(T) + (τ5 / (eps + β0))^2)
    α1  = d1 * (one(T) + (τ5 / (eps + β1))^2)
    α2  = d2 * (one(T) + (τ5 / (eps + β2))^2)
    αs  = α0 + α1 + α2
    return α0/αs, α1/αs, α2/αs
end

"""
    weno5z_left(vm2, vm1, v0, vp1, vp2) → vL

Left-biased WENO5-Z reconstruction at interface i+1/2.
Uses stencil (v_{i-2}, v_{i-1}, v_i, v_{i+1}, v_{i+2}).
Ideal weights: (d0, d1, d2) = (1/10, 3/5, 3/10).
"""
@inline function weno5z_left(vm2::T, vm1::T, v0::T, vp1::T, vp2::T) where {T}
    # Candidate 3rd-order polynomials (Jiang & Shu 1996, Eq. 2.10)
    q0 = ( T(1)/T(3))*vm2 + (-T(7)/T(6))*vm1 + (T(11)/T(6))*v0
    q1 = (-T(1)/T(6))*vm1 + ( T(5)/T(6))*v0  + ( T(1)/T(3))*vp1
    q2 = ( T(1)/T(3))*v0  + ( T(5)/T(6))*vp1 + (-T(1)/T(6))*vp2

    # Smoothness indicators (Jiang & Shu 1996, Eq. 2.17)
    β0 = T(13)/T(12)*(vm2 - 2*vm1 + v0 )^2 + T(1)/T(4)*(vm2 - 4*vm1 + 3*v0 )^2
    β1 = T(13)/T(12)*(vm1 - 2*v0  + vp1)^2 + T(1)/T(4)*(vm1 -         vp1  )^2
    β2 = T(13)/T(12)*(v0  - 2*vp1 + vp2)^2 + T(1)/T(4)*(3*v0 - 4*vp1 + vp2 )^2

    d0, d1, d2 = T(1)/T(10), T(6)/T(10), T(3)/T(10)
    ω0, ω1, ω2 = wenoz_weights(β0, β1, β2, d0, d1, d2)
    return ω0*q0 + ω1*q1 + ω2*q2
end

"""
    weno5z_right(vm1, v0, vp1, vp2, vp3) → vR

Right-biased WENO5-Z reconstruction at interface i+1/2.
Uses stencil (v_{i-1}, v_i, v_{i+1}, v_{i+2}, v_{i+3}).
Ideal weights: (d0, d1, d2) = (3/10, 3/5, 1/10) — mirror of left.
"""
@inline function weno5z_right(vm1::T, v0::T, vp1::T, vp2::T, vp3::T) where {T}
    # Candidate polynomials (mirror of left)
    q0 = (-T(1)/T(6))*vm1  + ( T(5)/T(6))*v0  + ( T(1)/T(3))*vp1
    q1 = ( T(1)/T(3))*v0   + ( T(5)/T(6))*vp1 + (-T(1)/T(6))*vp2
    q2 = (T(11)/T(6))*vp1  + (-T(7)/T(6))*vp2 + ( T(1)/T(3))*vp3

    β0 = T(13)/T(12)*(vm1 - 2*v0  + vp1)^2 + T(1)/T(4)*(vm1 -         vp1  )^2
    β1 = T(13)/T(12)*(v0  - 2*vp1 + vp2)^2 + T(1)/T(4)*(3*v0 - 4*vp1 + vp2 )^2
    β2 = T(13)/T(12)*(vp1 - 2*vp2 + vp3)^2 + T(1)/T(4)*(vp1 - 4*vp2 + 3*vp3)^2

    d0, d1, d2 = T(3)/T(10), T(6)/T(10), T(1)/T(10)
    ω0, ω1, ω2 = wenoz_weights(β0, β1, β2, d0, d1, d2)
    return ω0*q0 + ω1*q1 + ω2*q2
end

"""
    weno5z_reconstruct(v, i) → (vL, vR)

Reconstruct (left, right) interface values at i+1/2 from cell-average array v.
Requires ghost cells: v[i-2..i+3] must be valid (3 ≤ i ≤ length(v)-3).
"""
@inline function weno5z_reconstruct(v::AbstractVector, i::Int)
    vL = weno5z_left( v[i-2], v[i-1], v[i],   v[i+1], v[i+2])
    vR = weno5z_right(v[i-1], v[i],   v[i+1], v[i+2], v[i+3])
    return vL, vR
end

# ---------------------------------------------------------------------------
# 5th-order linear reconstruction (optimal weights, no WENO limiting)
# Used for high-order interface values in smooth flows.

"""
    linrec5_left(v1, v2, v3, v4, v5) → value at i+1/2

5th-order left-biased linear reconstruction at i+1/2 using stencil
(v_{i-2}, v_{i-1}, v_i, v_{i+1}, v_{i+2}). Fixed optimal weights.
"""
@inline function linrec5_left(v1::T, v2::T, v3::T, v4::T, v5::T) where {T}
    return (2*v1 - 13*v2 + 47*v3 + 27*v4 - 3*v5) / T(60)
end

"""
    linrec5_right(v1, v2, v3, v4, v5) → value at i+1/2

5th-order right-biased linear reconstruction at i+1/2 using stencil
(v_{i-1}, v_i, v_{i+1}, v_{i+2}, v_{i+3}). Mirror of linrec5_left.
"""
@inline function linrec5_right(v1::T, v2::T, v3::T, v4::T, v5::T) where {T}
    return (-3*v1 + 27*v2 + 47*v3 - 13*v4 + 2*v5) / T(60)
end
