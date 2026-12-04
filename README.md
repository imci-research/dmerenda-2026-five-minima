# Five Minima from Three Gaussian Kernels: On the Complexity of Quantum Clustering Potentials

Domenic Merenda  
Institute for Mathematical and Computational Inquiry (IMCI)  
dmerenda@imci-research.org  
4 December 2026  
Manuscript DOI: [10.5281/zenodo.24847041](https://doi.org/10.5281/zenodo.24847041)  
Software DOI: [10.5281/zenodo.24848251](https://doi.org/10.5281/zenodo.24848251)  
Repository: [imci-research/dmerenda-2026-five-minima](https://github.com/imci-research/dmerenda-2026-five-minima)  
Release: v1.0.0

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24848251.svg)](https://doi.org/10.5281/zenodo.24848251)

## Results

The example has three positively weighted Gaussian kernels with common isotropic bandwidth, exactly two density modes and at least five nondegenerate quantum-potential minima. The normalized original Gaussian weights are highly unequal. The effective coefficients in the JSON satisfy `w_i = c_i * exp(||a_i||^2/2)`, where `w_i` are the original weights.

## Verification

Run in the `certificate` directory with Python 3:

```sh
python3 verify_rational.py
python3 check_geometry.py
python3 certify_minima.py five_minima_short_boxes.json
```

The first command verifies the five minima by rational interval arithmetic on a decimal grid, using quotient-rule derivatives. The second checks the exact rational inequalities in the two-density-mode proof. The third verifies the five minima on a binary interval grid using the covariance-based derivatives. Both interval verifiers use exact 15-decimal box centers and a common radius of `1e-13`. Verification failures raise exceptions even with Python optimization enabled (`python3 -O`). The verification scripts require only the Python standard library. The certificate directory also contains the verification outputs and exact inputs.

## Building the manuscript

From the package root, with LaTeX and `latexmk` installed:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error paper.tex
```

The vector figure is included in `figure/`. To regenerate the numerical plot, install `mpmath`, `numpy`, and `matplotlib`, then run:

```sh
python3 figure/plot_counterexample.py certificate/five_minima_rational.json --outdir figure
```

The numerical profile and saddle markers are illustrative, not premises of the certified result. The box certificates establish at least five QC minima; the exact universal maximum remains open.

## Files

- `paper.tex`, `paper.pdf`: manuscript source and compiled PDF.
- `certificate/`: exact parameters, proof implementations and verification output.
- `figure/`: plot sources, data and rendered figures.
- `CITATION.cff`: machine-readable software citation.
- `SHA256SUMS.txt`: checksums of the package contents (excluding the checksum file itself).

