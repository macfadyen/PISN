#!/usr/bin/env julia
# run_benchmarks.jl — Performance benchmarks with CairoMakie figures
#
# Runs five test problems, measures timing, and produces publication-quality
# figures saved to docs/figures/.
#
# Usage:
#   julia --project=. scripts/run_benchmarks.jl
#
# Output figures:
#   docs/figures/fig_sod.png           — Sod shock tube: profiles + L1 convergence
#   docs/figures/fig_weno_conv.png     — WENO5-Z 5th-order reconstruction convergence
#   docs/figures/fig_sedov.png         — Sedov blast: 2D density map + radial profile
#   docs/figures/fig_detonation.png    — Detonation propagation + front tracking
#   docs/figures/fig_pisn_ic.png       — PISN progenitor IC + γ_eff(T) curve

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using PISN
using CairoMakie
using LaTeXStrings
using Printf

mkpath(joinpath(@__DIR__, "..", "docs", "figures"))
const FIGDIR = joinpath(@__DIR__, "..", "docs", "figures")

# ─────────────────────────────────────────────────────────────────────────────
# Common style
# ─────────────────────────────────────────────────────────────────────────────

const THEME = Theme(
    fontsize = 14,
    Axis = (xgridvisible=false, ygridvisible=false, spinewidth=1.0),
    Lines   = (linewidth=2.0,),
    Scatter = (markersize=8,),
)
set_theme!(THEME)

const COLORS = [:royalblue, :firebrick, :forestgreen, :darkorange, :purple]

# ─────────────────────────────────────────────────────────────────────────────
# Exact Riemann solver — Sod problem (Toro 2009, §4.3)
# ─────────────────────────────────────────────────────────────────────────────

function sod_exact(x::AbstractVector{Float64}, t::Float64; gamma::Float64=5/3)
    rho_L, v_L, P_L = 1.0, 0.0, 1.0
    rho_R, v_R, P_R = 0.125, 0.0, 0.1
    cs_L = sqrt(gamma * P_L / rho_L)
    cs_R = sqrt(gamma * P_R / rho_R)
    gm1 = gamma - 1.0;  gp1 = gamma + 1.0

    fk(P, Pk, csk, rhok) = P > Pk ?
        (P - Pk) * sqrt((2/((gamma+1)*rhok)) / (P + gm1/gp1 * Pk)) :
        2*csk/gm1 * ((P/Pk)^(gm1/(2*gamma)) - 1.0)
    dfk(P, Pk, csk, rhok) = P > Pk ?
        sqrt((2/((gamma+1)*rhok))/(P+gm1/gp1*Pk))*(1-(P-Pk)/(2*(P+gm1/gp1*Pk))) :
        (1/(rhok*csk))*(P/Pk)^(-(gp1)/(2*gamma))

    Pstar = 0.5*(P_L+P_R)
    for _ in 1:50
        f  = fk(Pstar,P_L,cs_L,rho_L)+fk(Pstar,P_R,cs_R,rho_R)+(v_R-v_L)
        df = dfk(Pstar,P_L,cs_L,rho_L)+dfk(Pstar,P_R,cs_R,rho_R)
        dP = -f/df;  Pstar += dP
        abs(dP) < 1e-12*Pstar && break
    end
    vstar     = 0.5*(v_L+v_R)+0.5*(fk(Pstar,P_R,cs_R,rho_R)-fk(Pstar,P_L,cs_L,rho_L))
    rhostar_L = rho_L*(Pstar/P_L)^(1/gamma)
    rhostar_R = rho_R*((Pstar/P_R+gm1/gp1)/(gm1/gp1*Pstar/P_R+1.0))
    S_L  = v_L - cs_L
    S_TL = vstar - sqrt(gamma*Pstar/rhostar_L)
    S_R  = v_R + cs_R*sqrt((gp1/(2*gamma))*Pstar/P_R+gm1/(2*gamma))

    rho_o = similar(x); v_o = similar(x); P_o = similar(x)
    for (k, xk) in enumerate(x)
        xi = xk/t
        if     xi <= S_L;  rho_o[k],v_o[k],P_o[k] = rho_L,    v_L,   P_L
        elseif xi <= S_TL
            v_f  = 2/gp1*(cs_L+gm1/2*v_L+xi)
            cs_f = cs_L+gm1/2*(v_L-v_f)
            rf   = rho_L*(cs_f/cs_L)^(2/gm1)
            rho_o[k],v_o[k],P_o[k] = rf, v_f, P_L*(rf/rho_L)^gamma
        elseif xi <= vstar; rho_o[k],v_o[k],P_o[k] = rhostar_L,vstar,Pstar
        elseif xi <= S_R;   rho_o[k],v_o[k],P_o[k] = rhostar_R,vstar,Pstar
        else;               rho_o[k],v_o[k],P_o[k] = rho_R,    v_R,  P_R
        end
    end
    return rho_o, v_o, P_o
end

# ─────────────────────────────────────────────────────────────────────────────
# 1. Sod shock tube convergence (z-direction, no cylindrical corrections)
# ─────────────────────────────────────────────────────────────────────────────
println("=== Benchmark 1: Sod shock tube ===")

γ_sod = 5.0/3.0;  t_sod = 0.2;  L_sod = 1.0

function run_sod(N::Int)
    dz   = L_sod / N
    dr   = L_sod / 4
    grid = CylGrid(1, N, dr, dz; r_min=dr/2, z_min=-L_sod/2, gamma=γ_sod)
    U    = sod_z_ic(grid; z_disc=0.0, gamma=γ_sod)
    bc   = BoundarySpec(BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW)
    elapsed = @elapsed evolve!(U, grid, bc, t_sod; cfl=0.5, gamma=γ_sod)
    ir, iz = interior_range(grid)
    i0     = first(ir)
    z_arr  = grid.z[iz]
    rho_num = [U[1, i0, j] for j in iz]
    P_num   = [(γ_sod-1)*(U[5,i0,j]-0.5*U[1,i0,j]*(U[3,i0,j]/max(U[1,i0,j],1e-30))^2)
               for j in iz]
    rho_ex, v_ex, P_ex = sod_exact(z_arr, t_sod)
    L1 = sum(abs.(rho_num .- rho_ex)) * dz / L_sod
    return (z=z_arr, rho=rho_num, P=P_num, rho_ex=rho_ex, P_ex=P_ex,
            L1=L1, elapsed=elapsed)
end

sod_Ns = [32, 64, 128, 256, 512]
sod_res = [run_sod(N) for N in sod_Ns]
for (N, r) in zip(sod_Ns, sod_res)
    @printf("  N=%4d  L1(ρ)=%.3e  t=%.3fs\n", N, r.L1, r.elapsed)
end
sod_rates = [log(sod_res[k].L1/sod_res[k+1].L1)/log(2) for k in 1:length(sod_Ns)-1]
@printf("  Convergence rates: %s\n", join([@sprintf("%.2f", r) for r in sod_rates], ", "))

# ── Figure 1 ──────────────────────────────────────────────────────────────────
fig1 = Figure(size=(1100, 380))
ax1a = Axis(fig1[1,1]; xlabel="z", ylabel="Density ρ",
            title="Sod shock tube  N=256, t=0.2  (z-direction)")
ax1b = Axis(fig1[1,2]; xlabel="z", ylabel="Pressure P")
ax1c = Axis(fig1[1,3]; xlabel="N", ylabel=L"L_1(\rho)",
            title=L"L_1 convergence",
            xscale=log10, yscale=log10)

d = sod_res[4]   # N=256
lines!(ax1a, d.z, d.rho_ex; color=:black, linestyle=:dash, label="Exact")
lines!(ax1a, d.z, d.rho;    color=COLORS[1], label="WENO5-Z")
axislegend(ax1a; position=:lt, framevisible=false)

lines!(ax1b, d.z, d.P_ex; color=:black, linestyle=:dash, label="Exact")
lines!(ax1b, d.z, d.P;    color=COLORS[1])

L1s = [r.L1 for r in sod_res]
scatter!(ax1c, Float64.(sod_Ns), L1s; color=COLORS[1], marker=:circle)
lines!(ax1c,   Float64.(sod_Ns), L1s; color=COLORS[1], label="WENO5-Z")
Nref = Float64.([32, 512])
lines!(ax1c, Nref, 0.11.*(Nref./32).^(-1.0); color=:grey, linestyle=:dot, label=L"N^{-1}")
axislegend(ax1c; position=:lb, framevisible=false)

save(joinpath(FIGDIR, "fig_sod.png"), fig1; px_per_unit=2)
println("  Saved fig_sod.png")

# ─────────────────────────────────────────────────────────────────────────────
# 2. WENO5-Z reconstruction convergence + smooth transport
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Benchmark 2: WENO5-Z convergence ===")

function weno_recon_error(N::Int)
    dx = 1.0/N
    xs = [(k-0.5)*dx for k in 1:N+6]
    f_avg = [(cos(2π*(xs[k]-dx/2))-cos(2π*(xs[k]+dx/2)))/(2π*dx) for k in eachindex(xs)]
    fL = weno5z_left(f_avg[1], f_avg[2], f_avg[3], f_avg[4], f_avg[5])
    return abs(fL - sin(2π*3.0*dx))
end

function linear_recon_error(N::Int)
    dx = 1.0/N
    xs = [(k-0.5)*dx for k in 1:N+6]
    f_avg = [(cos(2π*(xs[k]-dx/2))-cos(2π*(xs[k]+dx/2)))/(2π*dx) for k in eachindex(xs)]
    fL = linrec5_left(f_avg[1], f_avg[2], f_avg[3], f_avg[4], f_avg[5])
    return abs(fL - sin(2π*3.0*dx))
end

# Smooth advection convergence: measure L1 error at very early time
# so boundary contamination (at cs+v ≈ 2.3) hasn't reached the interior
function smooth_advect_L1(N::Int)
    dz    = 1.0/N
    dr    = 0.25
    gamma = 5.0/3.0
    # Short time: wave travels 0.05 units; boundary signal travels at most 0.12 units
    t_end = 0.05
    grid  = CylGrid(1, N, dr, dz; r_min=dr/2, z_min=-0.5, gamma=gamma)
    nr_g  = 1 + 2*NG;  nz_g = N + 2*NG
    U = zeros(Float64, NQ, nr_g, nz_g)
    for j in 1:nz_g, i in 1:nr_g
        z   = grid.z[j]
        rho = 1.0 + 0.1*sin(2π*z/1.0)
        U[:,i,j] .= ideal_prim_to_cons(rho, 0.0, 1.0, 0.0, 1.0; gamma=gamma)
    end
    bc = BoundarySpec(BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW)
    evolve!(U, grid, bc, t_end; cfl=0.4, gamma=gamma)
    ir, iz = interior_range(grid)
    i0 = first(ir)
    # Only evaluate in the central half of the domain to avoid BC contamination
    N_half = div(N, 4)
    iz_inner = iz[N_half:end-N_half]
    z_arr  = grid.z[iz_inner]
    rho_ex = [1.0 + 0.1*sin(2π*(z-t_end)/1.0) for z in z_arr]
    rho_num = [U[1, i0, j] for j in iz_inner]
    return sum(abs.(rho_num .- rho_ex)) * dz / (length(iz_inner)*dz)
end

N_weno = [8, 16, 32, 64, 128, 256]
errs_weno   = weno_recon_error.(N_weno)
errs_linear = linear_recon_error.(N_weno)
rates_weno  = [log(errs_weno[k]/errs_weno[k+1])/log(2) for k in 1:length(N_weno)-1]
@printf("  WENO5-Z recon rates: %s\n",
        join([@sprintf("%.2f", r) for r in rates_weno], ", "))

N_trans = [16, 32, 64, 128, 256]
L1_trans = smooth_advect_L1.(N_trans)
rates_trans = [log(L1_trans[k]/L1_trans[k+1])/log(2) for k in 1:length(L1_trans)-1]
@printf("  Smooth advect rates: %s\n",
        join([@sprintf("%.2f", r) for r in rates_trans], ", "))
for (N, L1) in zip(N_trans, L1_trans)
    @printf("  N=%4d  L1=%.3e\n", N, L1)
end

# ── Figure 2 ──────────────────────────────────────────────────────────────────
fig2 = Figure(size=(900, 420))
ax2a = Axis(fig2[1,1]; xlabel="N", ylabel="Reconstruction error",
            title="WENO5-Z reconstruction  (f = sin 2πx)",
            xscale=log10, yscale=log10)
ax2b = Axis(fig2[1,2]; xlabel="N", ylabel=L"L_1(\rho)",
            title="Smooth density advection (vz=1, t=0.05)",
            xscale=log10, yscale=log10)

Nf = Float64.(N_weno)
lines!(ax2a, Nf, errs_weno;   color=COLORS[1], label="WENO5-Z")
scatter!(ax2a, Nf, errs_weno; color=COLORS[1], marker=:circle)
lines!(ax2a, Nf, errs_linear; color=COLORS[2], linestyle=:dash, label="Linear 5-pt")
scatter!(ax2a, Nf, errs_linear; color=COLORS[2], marker=:utriangle)
Nref = Float64.([8, 256])
lines!(ax2a, Nref, 0.5.*(Nref./8).^(-5.0); color=:grey, linestyle=:dot, label=L"N^{-5}")
lines!(ax2a, Nref, 0.5.*(Nref./8).^(-1.0); color=:grey, linestyle=:dashdot, label=L"N^{-1}")
axislegend(ax2a; position=:lb, framevisible=false)

lines!(ax2b, Float64.(N_trans), L1_trans;   color=COLORS[1], label="WENO5-Z (evolve!)")
scatter!(ax2b, Float64.(N_trans), L1_trans; color=COLORS[1], marker=:circle)
Nref2 = Float64.([16, 256])
lines!(ax2b, Nref2, 4.0.*(Nref2./16).^(-5.0); color=:grey, linestyle=:dot, label=L"N^{-5}")
axislegend(ax2b; position=:lb, framevisible=false)

save(joinpath(FIGDIR, "fig_weno_conv.png"), fig2; px_per_unit=2)
println("  Saved fig_weno_conv.png")

# ─────────────────────────────────────────────────────────────────────────────
# 3. Sedov blast wave
#    64×64 grid on [0, 1.5] × [0, 1.5] — large enough that shock stays inside
#    to t=0.5; large enough cells to keep dt reasonable
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Benchmark 3: Sedov blast ===")

nr_sed = 64;  nz_sed = 64
L_sed  = 1.5
dr_sed = L_sed / nr_sed;  dz_sed = L_sed / nz_sed
γ_sed  = 5.0/3.0;  E_sed = 1.0;  rho_bg = 1.0

grid_sed = CylGrid(nr_sed, nz_sed, dr_sed, dz_sed;
                   r_min=0.0, z_min=0.0, gamma=γ_sed)
U_sed  = sedov_ic(grid_sed; E_tot=E_sed, rho_bg=rho_bg, P_bg=1e-5, gamma=γ_sed)
bc_sed = BoundarySpec(BC_AXIS, BC_OUTFLOW, BC_REFLECT_Z, BC_OUTFLOW)

# Analytic: R_s = C (E_eff/ρ)^{1/5} t^{2/5},  C ≈ 1.033 for γ=5/3, 3D.
# The equatorial reflecting BC mirrors the half-plane, so the effective energy
# seen by the Sedov solution is 2×E_sed.  Only early snapshots tracked here.
C_sed  = 1.033
E_eff  = 2.0 * E_sed
t_snap = [0.1, 0.2, 0.3]
R_meas = Float64[];  t_meas = Float64[]

# Radial binning helper
function radial_pressure(U, grid, R_max=1.5, nb=60)
    ir, iz = interior_range(grid)
    R_bins = range(0, R_max, length=nb+1)
    P_sum  = zeros(nb);  n_sum = zeros(Int, nb)
    γ = grid.gamma
    for i in ir, j in iz
        R = sqrt(grid.r[i]^2 + grid.z[j]^2)
        k = searchsortedfirst(R_bins, R) - 1
        1 <= k <= nb || continue
        vr = U[2,i,j]/max(U[1,i,j],1e-30)
        vz = U[3,i,j]/max(U[1,i,j],1e-30)
        P  = (γ-1)*(U[5,i,j] - 0.5*U[1,i,j]*(vr^2+vz^2))
        P_sum[k] += P;  n_sum[k] += 1
    end
    R_mid = [(R_bins[k]+R_bins[k+1])/2 for k in 1:nb]
    P_avg = P_sum ./ max.(n_sum, 1)
    return R_mid, P_avg
end

t_current = 0.0
for t_target in t_snap
    local elapsed = @elapsed begin
        global t_current
        t_current = evolve!(U_sed, grid_sed, bc_sed, t_target; cfl=0.4, gamma=γ_sed)
    end
    R_mid, P_avg = radial_pressure(U_sed, grid_sed)
    R_shock = R_mid[argmax(P_avg)]
    push!(R_meas, R_shock);  push!(t_meas, t_current)
    R_an = C_sed * (E_eff/rho_bg)^0.2 * t_current^0.4
    @printf("  t=%.2f  R_shock=%.4f  R_analytic=%.4f  ratio=%.2f  t=%.1fs\n",
            t_current, R_shock, R_an, R_shock/R_an, elapsed)
end

# Final density snapshot for 2D plot
ir_s, iz_s = interior_range(grid_sed)
rho_2d = U_sed[1, ir_s, iz_s]
r_s_arr = grid_sed.r[ir_s];  z_s_arr = grid_sed.z[iz_s]
R_an_t  = C_sed .* (E_eff/rho_bg)^0.2 .* collect(range(0.05, 0.35, length=60)).^0.4

# ── Figure 3 ──────────────────────────────────────────────────────────────────
fig3 = Figure(size=(950, 420))
ax3a = Axis(fig3[1,1]; aspect=1,
            xlabel="r  (code units)", ylabel="z  (code units)",
            title="Sedov blast — log₁₀ density  (t=0.5)")
hm = heatmap!(ax3a, r_s_arr, z_s_arr, log10.(max.(rho_2d, 1e-2));
              colormap=:hot, colorrange=(0.0, 2.5))
Colorbar(fig3[1,1][1,2], hm; label=L"\log_{10}\rho")

ax3b = Axis(fig3[1,2]; xlabel="t  (code units)", ylabel=L"R_\mathrm{shock}",
            title="Shock radius vs time")
lines!(ax3b, range(0.05,0.35,length=60), R_an_t;
       color=:black, linestyle=:dash, label=L"C(E/\rho)^{1/5} t^{2/5}")
scatter!(ax3b, t_meas, R_meas; color=COLORS[1], marker=:circle, markersize=12,
         label="Simulation")
axislegend(ax3b; position=:lt, framevisible=false)

save(joinpath(FIGDIR, "fig_sedov.png"), fig3; px_per_unit=2)
println("  Saved fig_sedov.png")

# ─────────────────────────────────────────────────────────────────────────────
# 4. Detonation propagation
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Benchmark 4: Detonation propagation ===")

nr_det = 4;  nz_det = 200;  dz_det = Float64(2e8);  dr_det = Float64(2e8)
grid_det = CylGrid(nr_det, nz_det, dr_det, dz_det;
                   r_min=Float64(1e11), z_min=0.0, gamma=Float64(-1))
bp_det = BurningParams{Float64}(5.0e17, 1.9e17, 2.0e9, 4.0e10, 1e-3, 1e-4, 5e8)
U_det  = detonation_z_ic(grid_det;
                          rho_fuel=Float64(1e7), T_fuel=Float64(2e8),
                          T_hot=Float64(1e10), N_hot=25, xi_O_fuel=Float64(1.0))
bc_det = BoundarySpec(BC_AXIS, BC_OUTFLOW, BC_OUTFLOW, BC_OUTFLOW)

function det_slice(U, grid)
    ir, iz = interior_range(grid)
    i0 = first(ir)
    W  = allocate_primitives(U)
    update_primitives!(W, U, grid)
    z_arr  = grid.z[iz] ./ 1e10   # units of 10^10 cm
    xi_O   = [U[6,i0,j] / max(U[1,i0,j],1e-50) for j in iz]
    T_arr  = [W[9,i0,j]  for j in iz]
    return z_arr, xi_O, T_arr
end

function front_z_det(U, grid)
    ir, iz = interior_range(grid)
    i0 = first(ir)
    for j in reverse(iz)
        U[6,i0,j]/max(U[1,i0,j],1e-50) < 0.5 && return grid.z[j]/1e10
    end
    return grid.z[first(iz)]/1e10
end

z0_d, xi0_d, T0_d = det_slice(U_det, grid_det)
z_f0 = front_z_det(U_det, grid_det)

t1_det = 2.0
el1 = @elapsed evolve!(U_det, grid_det, bc_det, t1_det; cfl=0.4, bp=bp_det)
z2_d, xi2_d, T2_d = det_slice(U_det, grid_det)
z_f2 = front_z_det(U_det, grid_det)

t2_det = 8.0
el2 = @elapsed evolve!(U_det, grid_det, bc_det, t2_det; cfl=0.4, bp=bp_det)
z8_d, xi8_d, T8_d = det_slice(U_det, grid_det)
z_f8 = front_z_det(U_det, grid_det)

q_O  = 5.0e17;  γ_det = 5.0/3.0
D_CJ = sqrt(2*(γ_det^2-1)*q_O)
D_sim = (z_f8 - z_f2)*1e10 / (t2_det - t1_det)
@printf("  D_sim = %.3e cm/s,  D_CJ = %.3e cm/s,  ratio = %.2f\n",
        D_sim, D_CJ, D_sim/D_CJ)
@printf("  Front: z(t=0)=%.2f, z(t=2)=%.2f, z(t=8)=%.2f  (×10^10 cm)\n",
        z_f0, z_f2, z_f8)
@printf("  Times: 0→2s: %.1fs,  2→8s: %.1fs\n", el1, el2)

# ── Figure 4 ──────────────────────────────────────────────────────────────────
fig4 = Figure(size=(1050, 420))
ax4a = Axis(fig4[1,1];
            xlabel=L"z\ (10^{10}\ \mathrm{cm})",
            ylabel=L"\xi_O",
            title="Oxygen detonation front  (Stage 1 EOS, burning)")
ax4b = Axis(fig4[1,2];
            xlabel=L"z\ (10^{10}\ \mathrm{cm})",
            ylabel="Temperature  T (K)",
            title="Post-shock temperature")

for (z_arr, xi, T_arr, lab, col) in [
        (z0_d, xi0_d, T0_d, "t = 0 s",  COLORS[3]),
        (z2_d, xi2_d, T2_d, "t = 2 s",  COLORS[1]),
        (z8_d, xi8_d, T8_d, "t = 8 s",  COLORS[2]),
    ]
    lines!(ax4a, z_arr, xi;    color=col, label=lab)
    lines!(ax4b, z_arr, T_arr; color=col, label=lab)
end
hlines!(ax4a, [0.5]; color=:grey, linestyle=:dot, linewidth=1)
axislegend(ax4a; position=:lt, framevisible=false)
axislegend(ax4b; position=:lt, framevisible=false)

# Annotate D_sim and D_CJ
text!(ax4a, 0.1, 0.55;
      text=@sprintf("D_sim = %.2f × D_CJ", D_sim/D_CJ),
      fontsize=12, color=:black)

save(joinpath(FIGDIR, "fig_detonation.png"), fig4; px_per_unit=2)
println("  Saved fig_detonation.png")

# ─────────────────────────────────────────────────────────────────────────────
# 5. PISN progenitor IC — density profile + γ_eff(T) curve
# ─────────────────────────────────────────────────────────────────────────────
println("\n=== Benchmark 5: PISN progenitor IC ===")

M_He_p = Float64(1.6e35);  R_He_p = Float64(2e10);  T_c_p = Float64(1e10)
nr_p = 32;  nz_p = 32;  dr_p = Float64(7e8);  dz_p = Float64(7e8)
grid_p = CylGrid(nr_p, nz_p, dr_p, dz_p;
                 r_min=0.0, z_min=0.0, gamma=Float64(-1))

el_ic = @elapsed begin
    U_p = pisn_analytic_ic(grid_p; M_He=M_He_p, R_He=R_He_p, T_c=T_c_p,
                            xi_O_core=Float64(0.9))
end
@printf("  IC build: %.3f s\n", el_ic)

el_grav = @elapsed begin
    grav_p = GravityState(grid_p)
    update_gravity!(grav_p, U_p, grid_p)
end
@printf("  Gravity:  %.3f s\n", el_grav)

W_p = allocate_primitives(U_p)
update_primitives!(W_p, U_p, grid_p)

ir_p, iz_p = interior_range(grid_p)
j0_p = first(iz_p)
r_arr_p  = [grid_p.r[i] / R_He_p for i in ir_p]
rho_arr_p = [U_p[1,i,j0_p] for i in ir_p]
T_arr_p   = [W_p[9,i,j0_p] for i in ir_p]
phi_arr_p = [grav_p.phi[i,j0_p] for i in ir_p]

# Lane-Emden n=3 solution via RK4
function lane_emden_profile(R_He, rho_c_in)
    ξ₁ = 6.8968
    dξ = ξ₁ / 8000
    θ = 1.0;  dθ = 0.0;  ξ = 1e-6
    ξ_arr = Float64[];  θ_arr = Float64[]
    while ξ <= ξ₁ + dξ
        push!(ξ_arr, ξ);  push!(θ_arr, max(θ, 0.0))
        k1θ = dθ;         k1dθ = -2/ξ*dθ - θ^3
        k2θ = dθ+0.5*dξ*k1dθ; k2dθ = -2/(ξ+0.5*dξ)*(dθ+0.5*dξ*k1dθ)-(θ+0.5*dξ*k1θ)^3
        θ  += dξ*k2θ;  dθ += dξ*k2dθ;  ξ += dξ
    end
    α = R_He / ξ₁
    return ξ_arr .* α ./ R_He, rho_c_in .* θ_arr.^3, T_c_p .* θ_arr
end
R_le, rho_le, T_le = lane_emden_profile(R_He_p, rho_arr_p[1])

# γ_eff(T) at PISN conditions
T_curve = exp10.(range(7, 11, length=300))
γ_curve = [gamma_eff(Float64(1e5), T, Float64(0.9), Float64(0.0)) for T in T_curve]

# ── Figure 5 ──────────────────────────────────────────────────────────────────
fig5 = Figure(size=(1050, 420))
ax5a = Axis(fig5[1,1];
            xlabel=L"R / R_\mathrm{He}", ylabel=L"\rho\ (\mathrm{g\ cm^{-3}})",
            title="PISN progenitor (80 M☉ He-core)",
            yscale=log10)
ax5b = Axis(fig5[1,2];
            xlabel=L"T\ (\mathrm{K})", ylabel=L"\gamma_\mathrm{eff}(T)",
            title="Effective adiabatic index  (Stage 1 EOS)",
            xscale=log10)

lines!(ax5a, R_le, max.(rho_le, 1.0); color=:black, linestyle=:dash, label="Lane-Emden n=3")
scatter!(ax5a, r_arr_p, max.(rho_arr_p, 1.0); color=COLORS[1], markersize=7,
         label="PISN.jl  (32×32)")
lines!(ax5a, r_arr_p, max.(rho_arr_p, 1.0); color=COLORS[1], linewidth=1)
vlines!(ax5a, [0.5]; color=:grey, linestyle=:dot, linewidth=1)
axislegend(ax5a; position=:rt, framevisible=false)

lines!(ax5b, T_curve, γ_curve; color=COLORS[1])
hlines!(ax5b, [4/3]; color=:black, linestyle=:dash, linewidth=1.5,
        label=L"\gamma = 4/3\ \ (\mathrm{pair\ instability\ onset})")
hlines!(ax5b, [5/3]; color=:grey,  linestyle=:dot, linewidth=1.5,
        label=L"\gamma = 5/3\ \ (\mathrm{ideal\ gas})")
vlines!(ax5b, [T_c_p]; color=COLORS[2], linestyle=:dashdot, linewidth=1.5,
        label=L"T_c = 10^{10}\ \mathrm{K}")
ylims!(ax5b, 1.30, 1.71)
axislegend(ax5b; position=:lb, framevisible=false)

save(joinpath(FIGDIR, "fig_pisn_ic.png"), fig5; px_per_unit=2)
println("  Saved fig_pisn_ic.png")

# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
L1_sod_256 = sod_res[4].L1;  L1_sod_512 = sod_res[5].L1
println("""
\n╔══════════════════════════════════════════════════════════════════╗
║             PERFORMANCE BENCHMARK SUMMARY                        ║
╠══════════════════════════════════════════════════════════════════╣
║  Test                           Result         Wall time (s)    ║
╠══════════════════════════════════════════════════════════════════╣""")
@printf("║  Sod z-dir  N=32               L1(ρ)=%.3e    %6.3f          ║\n",
        sod_res[1].L1, sod_res[1].elapsed)
@printf("║  Sod z-dir  N=256              L1(ρ)=%.3e    %6.3f          ║\n",
        L1_sod_256, sod_res[4].elapsed)
@printf("║  Sod z-dir  N=512              L1(ρ)=%.3e    %6.3f          ║\n",
        L1_sod_512, sod_res[5].elapsed)
@printf("║  WENO5-Z recon (N=256)         err  =%.3e    —               ║\n",
        weno_recon_error(256))
@printf("║  Smooth advect N=256 (evolve!) L1(ρ)=%.3e    —               ║\n",
        L1_trans[end])
@printf("║  Sedov 64×64 (to t=0.3)        R/R_an=%.3f       —               ║\n",
        last(R_meas)/(C_sed*(E_eff/rho_bg)^0.2*last(t_meas)^0.4))
@printf("║  Detonation 4×200              D/D_CJ=%.2f        %6.1f          ║\n",
        D_sim/D_CJ, el1+el2)
@printf("║  PISN IC build (32×32)         —              %6.3f          ║\n", el_ic)
@printf("║  PISN gravity (32×32)          —              %6.3f          ║\n", el_grav)
println("╚══════════════════════════════════════════════════════════════════╝")
println("\nAll figures saved to docs/figures/")
