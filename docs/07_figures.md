# Paper Figures

Figure scripts are in `paper/scripts/`. The compiled paper is `paper/paper.pdf`.
Generated figures land in `paper/figures/`.

---

## Figure 1 — Non-rotating PISN validation (`fig_validation.pdf`)

**Script**: `paper/scripts/make_fig1.jl`

**Panel layout** (2 columns):
- Left: 2D density map at t=50 s (log scale, cylindrical half-plane)
- Top-right: Explosion energy E_exp(t) and Ni56 mass M_Ni(t) compared to published
  1D results (Heger & Woosley 2002) and 2D results (Chen+ 2011, Gilmer+ 2017)
- Bottom-right: RT mixing extent vs resolution (N=128, 256, 512) — convergence study

**Data sources**:
- `data/snapshots/run_nr_{128,256,512}/` — non-rotating runs at three resolutions
- `data/reference/chen2011_*.csv` — digitized Chen+ 2011 data
- `data/reference/gilmer2017_*.csv` — digitized Gilmer+ 2017 data
- `data/reference/heger2002_1d.csv` — 1D KEPLER reference (Heger & Woosley 2002)

**Scientific purpose**: Validate the WENO5-Z FV solver against published non-rotating
PISN results. Demonstrate 5th-order convergence of RT mixing extent, improving on all
published 2D PISN simulations which use 2nd-order PPM.

---

## Figure 2 — Rotating PISN morphology (`fig_rotating_pisn.pdf`)

**Script**: `paper/scripts/make_fig2.jl`

**Panel layout** (3 columns × 3 rows):
- Columns: t = -5 s (pre-bounce), t = 0 (maximum compression), t = 30 s (expansion)
- Rows: log density / temperature / X_Ni (Ni56 mass fraction)
- Bernoulli parameter Be=0 contour overlaid to show bound/unbound boundary

**Data source**: `data/snapshots/run_rot_100_0.5/` — fiducial rotating run
(M_He=100 M☉, v/v_crit=0.5, 512×512 grid)

**Scientific purpose**: Illustrate the qualitative morphology of a rotating PISN —
prolate collapse axis, equatorial fallback, asymmetric Ni56 distribution — compared
to the spherically symmetric non-rotating case.

---

## Figure 3 — Fallback mass and Ni56 yield vs rotation (`fig_mbh_vs_rotation.pdf`)

**Script**: `paper/scripts/make_fig3.jl`

**Panel layout** (1 row × 3 columns):
- Left: M_fb (= M_BH) vs v/v_crit for several M_He values; pair-instability gap shaded
- Middle: r_circ / r_ISCO vs v/v_crit (disk formation threshold r_circ > r_ISCO)
- Right: M_Ni in unbound ejecta vs v/v_crit

**Data source**: `data/survey/survey_results.csv` — one row per (M_He, v/v_crit) model

**Scientific purpose**: Map the boundary of the pair-instability mass gap as a function
of rotation rate. Identify the rotation threshold above which fallback produces a
mass-gap BH (M_BH ∈ 50–130 M☉), directly relevant to GW190521.

---

## Figure 4 — Rotating PISN fate diagram (`fig_fate_diagram.pdf`)

**Script**: `paper/scripts/make_fig4.jl`

**Layout**: 2D scatter/contour plot in the (M_He, v/v_crit) plane. Each model is a
symbol colored by M_fb and shaped by qualitative fate:
- Circle: complete PISN (M_fb=0, no remnant)
- Triangle: partial disruption + mass-gap BH
- Square: pulsational PISN (PPISN)
- Cross: direct collapse (no explosion)

M_fb=50 M☉ contour drawn as dashed line (lower edge of pair-instability gap).

**Data sources**:
- `data/survey/survey_results.csv` — explosion diagnostics
- `data/survey/survey_fates.csv` — fate classification per model

**Scientific purpose**: Provide a comprehensive fate diagram for rotating massive stars
in the PISN/PPISN mass range, enabling LIGO/Virgo population synthesis and JWST
transient predictions.

---

## Building the figures and paper

```bash
# Build all figures (requires simulation data)
julia --project=. paper/scripts/make_fig1.jl
julia --project=. paper/scripts/make_fig2.jl
julia --project=. paper/scripts/make_fig3.jl
julia --project=. paper/scripts/make_fig4.jl

# Compile the paper
cd paper && make
```

The Makefile runs `pdflatex` + `bibtex` twice to resolve cross-references.

## Pre-generated figures

The repository includes pre-generated PDF figures in `paper/figures/` from
placeholder data (sufficient to compile the paper and check layout):
- `fig_validation.pdf`
- `fig_rotating_pisn.pdf`
- `fig_mbh_vs_rotation.pdf`
- `fig_fate_diagram.pdf`
