# Makefile — PISN paper build system
#
# Targets:
#   make            — build paper.pdf  (default)
#   make figures    — regenerate all figures from simulation data
#   make fig1       — regenerate fig_validation.pdf only
#   make fig2       — regenerate fig_rotating_pisn.pdf only
#   make fig3       — regenerate fig_mbh_vs_rotation.pdf only
#   make fig4       — regenerate fig_fate_diagram.pdf only
#   make clean      — remove LaTeX auxiliary files
#   make cleanall   — remove aux files AND paper.pdf
#   make open       — open paper.pdf (macOS)
#   make wc         — word count (texcount)
#   make spell      — spell check (aspell)
#
# Requirements:
#   LaTeX:  latexmk, pdflatex (TeX Live or MacTeX)
#   Julia:  julia with project at ../  (for figure scripts)
#           CairoMakie and LaTeXStrings must be added to the project:
#           julia --project=.. -e 'using Pkg; Pkg.add(["CairoMakie","LaTeXStrings"])'
#   Tools:  texcount, aspell  (optional; for wc/spell targets)

PAPER      = paper
JULIA      = julia --project=..
SCRIPT_DIR = scripts
FIG_DIR    = figures

# LaTeX flags
LATEXMK_FLAGS = -pdf -interaction=nonstopmode -halt-on-error

# -----------------------------------------------------------------------
# Default target: build the PDF
# -----------------------------------------------------------------------

.PHONY: all figures fig1 fig2 fig3 fig4 clean cleanall open wc spell

all: $(PAPER).pdf

$(PAPER).pdf: $(PAPER).tex references.bib \
              $(FIG_DIR)/fig_validation.pdf \
              $(FIG_DIR)/fig_rotating_pisn.pdf \
              $(FIG_DIR)/fig_mbh_vs_rotation.pdf \
              $(FIG_DIR)/fig_fate_diagram.pdf
	latexmk $(LATEXMK_FLAGS) $(PAPER).tex

# -----------------------------------------------------------------------
# Figure targets (each depends on the corresponding Julia script)
# -----------------------------------------------------------------------

figures: fig1 fig2 fig3 fig4

fig1: $(FIG_DIR)/fig_validation.pdf
fig2: $(FIG_DIR)/fig_rotating_pisn.pdf
fig3: $(FIG_DIR)/fig_mbh_vs_rotation.pdf
fig4: $(FIG_DIR)/fig_fate_diagram.pdf

$(FIG_DIR)/fig_validation.pdf: $(SCRIPT_DIR)/make_fig1.jl
	$(JULIA) $(SCRIPT_DIR)/make_fig1.jl

$(FIG_DIR)/fig_rotating_pisn.pdf: $(SCRIPT_DIR)/make_fig2.jl
	$(JULIA) $(SCRIPT_DIR)/make_fig2.jl

$(FIG_DIR)/fig_mbh_vs_rotation.pdf: $(SCRIPT_DIR)/make_fig3.jl
	$(JULIA) $(SCRIPT_DIR)/make_fig3.jl

$(FIG_DIR)/fig_fate_diagram.pdf: $(SCRIPT_DIR)/make_fig4.jl
	$(JULIA) $(SCRIPT_DIR)/make_fig4.jl

# -----------------------------------------------------------------------
# Utility targets
# -----------------------------------------------------------------------

clean:
	latexmk -c $(PAPER).tex
	rm -f $(PAPER).bbl $(PAPER).blg

cleanall: clean
	rm -f $(PAPER).pdf

open: $(PAPER).pdf
	open $(PAPER).pdf

# Word count (requires texcount: brew install texcount or texlive-extra-utils)
wc:
	texcount -sum -1 $(PAPER).tex

# Spell check (requires aspell: brew install aspell)
spell:
	aspell --lang=en_US --mode=tex check $(PAPER).tex

# -----------------------------------------------------------------------
# Help
# -----------------------------------------------------------------------

help:
	@echo "Targets:"
	@echo "  make           Build paper.pdf"
	@echo "  make figures   Regenerate all figures"
	@echo "  make fig1..4   Regenerate individual figure"
	@echo "  make clean     Remove LaTeX aux files"
	@echo "  make cleanall  Remove aux files and paper.pdf"
	@echo "  make open      Open paper.pdf (macOS)"
	@echo "  make wc        Word count (requires texcount)"
	@echo "  make spell     Spell check (requires aspell)"
