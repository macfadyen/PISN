# PISN.jl — 2D Pair-Instability Supernovae with Rotation

A 2D axisymmetric WENO5-Z finite-volume solver for pair-instability supernovae (PISNe)
of rapidly rotating massive stars, written in Julia with GPU support via
[KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl).

## Science motivation

Rapid rotation may produce **asymmetric** pair-instability explosions in which equatorial
material remains gravitationally bound and falls back to form a black hole in the
otherwise-empty pair-instability mass gap (~50–130 M☉). This directly addresses the
LIGO/Virgo detection of GW190521 (component mass ~85 M☉). No multi-D simulation of a
rotating PISN has been published; all existing 2D/3D PISN codes use non-rotating
progenitors and 2nd-order (PPM) spatial accuracy.

**Secondary goals:**
- Rayleigh-Taylor mixing at composition interfaces (Si/O, O/He) at 5th-order accuracy
- Latitude-dependent Ni56 yield for JWST / Rubin-LSST light-curve predictions
- Equatorial-fallback disk formation and potential PISN + GRB transient
- Pair-instability gap boundary as a function of rotation rate and metallicity

## Features

| Feature | Status |
|---------|--------|
| WENO5-Z (Borges et al. 2008) + characteristic reconstruction | ✓ |
| HLLC Riemann solver (Toro 2009, §10.4) | ✓ |
| SSP-RK3 time integration (Shu-Osher) | ✓ |
| Stage 1 EOS: ideal gas + radiation + e⁺e⁻ pairs | ✓ |
| 2-species Arrhenius nuclear burning (O→Si→Ni) | ✓ |
| Monopole + l=0,2,4,6,8 Legendre multipole self-gravity | ✓ |
| KernelAbstractions.jl (CPU / CUDA / Metal backends) | ✓ |
| Analytic PISN progenitor IC (Lane-Emden n=3 polytrope) | ✓ |
| Explosion diagnostics (ejecta mass, BH mass, disk formation) | ✓ |
| Full Helmholtz EOS (Timmes & Swesty 2000) | planned Phase 3 |
| AMR / FMR 3-level refinement | planned Phase 2e |

## Quick start

```julia
julia --project=.
julia> using PISN
julia> include("scripts/run_pisn_nr.jl")
```

## Running the tests

```
julia --project=. test/runtests.jl
```

Expected output:
```
PISN Phase 1 test suite |   84     84  3.2s
PISN Phase 2 test suite |  904    904  5.1s
```

All **988 tests pass** (84 Phase 1 + 904 Phase 2).

## Documentation

The `docs/` directory contains narrative documentation:

| File | Content |
|------|---------|
| [01_overview.md](docs/01_overview.md) | Project overview and architecture |
| [02_numerical_method.md](docs/02_numerical_method.md) | WENO5-Z, HLLC, SSP-RK3 |
| [03_eos.md](docs/03_eos.md) | Stage 1 equation of state |
| [04_gravity.md](docs/04_gravity.md) | Multipole self-gravity |
| [05_nuclear_burning.md](docs/05_nuclear_burning.md) | Nuclear burning network |
| [06_test_suite.md](docs/06_test_suite.md) | Complete test descriptions (988 tests) |
| [07_figures.md](docs/07_figures.md) | Paper figure descriptions |

## Repository layout

```
PISN/
├── src/                  Julia source code
│   ├── PISN.jl           Module entry point and exports
│   ├── eos.jl            Stage 1 EOS
│   ├── weno5z.jl         WENO5-Z scalar reconstruction
│   ├── characteristic.jl Characteristic reconstruction
│   ├── riemann.jl        HLLC Riemann solvers
│   ├── geometry.jl       CylGrid, CFL, floors
│   ├── primitives.jl     Conservative → primitive conversion
│   ├── nuclear_burning.jl Arrhenius burning + diagnostics
│   ├── gpu_kernels.jl    KernelAbstractions GPU kernels
│   ├── rk3.jl            SSP-RK3 + ghost fill + evolve!
│   ├── initial_conditions.jl All IC generators
│   ├── io.jl             HDF5 I/O + explosion diagnostics
│   └── gravity.jl        Multipole Poisson solver
├── test/                 Test suite (988 tests)
├── scripts/              Simulation run scripts
├── paper/                LaTeX manuscript + figure scripts
├── docs/                 Narrative documentation
├── data/                 Simulation output (gitignored)
├── CLAUDE_PISN.md        Development specification
└── CHANGES.md            Session-by-session change log
```

## Hardware targets

- **Development**: Apple M3 Max (48 GB, Metal backend)
- **Production**: NVIDIA A100 (CUDA backend)

## References

- Borges et al. (2008): WENO5-Z reconstruction — *J. Comput. Phys.* 227, 3191
- Toro (2009): HLLC Riemann solver — *Riemann Solvers and Numerical Methods* §10.4
- Timmes & Swesty (2000): Helmholtz EOS — *ApJS* 126, 501
- Chen et al. (2011): 2D non-rotating PISN — *ApJ* 729, 16
- Gilmer et al. (2017): 2D PISN with CASTRO — *ApJ* 846, 100
- Heger & Woosley (2002): 1D PISN nucleosynthesis — *ApJ* 567, 532
