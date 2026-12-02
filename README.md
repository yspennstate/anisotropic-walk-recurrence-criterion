# An exact recurrence criterion for vertically inhomogeneous planar walks

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Overview

For the nearest-neighbor random walk on $\mathbb{Z}^2$ with vertical step probability $p_j \in (0, 1/2]$ and horizontal step probability $1/2 - p_j$ at height $j$ (with $p_r < 1/2$ for at least one row $r$), write $B(n) = \sum_{|j| \le n} p_j^{-1}$. We prove without any symmetry, monotonicity, ellipticity, or regularity hypothesis that the walk is recurrent if and only if
$$\sum_{n = 1}^\infty \frac{1}{\sqrt{n B(n)}} = \infty.$$
In particular, $p_j = \{2[1 + (1 + \log(1 + |j|))^2]\}^{-1}$ defines a recurrent walk with $\sum B(n)^{-1} < \infty$, answering Question 1 of Csáki and Földes (2024) and disproving the conjectured converse of the Nash–Williams square-cutset condition. An independent direct planar rectangular-cutoff proof of recurrence for this counterexample is also included.

## Contents

- `main.tex` / `main.pdf`: Full paper in `amsart` format.
- `figures/`: Vector PDF figures (`fig1_anisotropic_walk_geometry_and_layers.pdf`, `fig2_exact_recurrence_series_phase_diagram.pdf`, `fig3_return_probability_and_sojourn_verification.pdf`).
- `verify_independent.py`: Standalone exact-rational Python verification suite (2,089 adversarial capacity checks over $\mathbb{Q}$, dense and Fourier cylinder checks, Tonelli/trigonometric audits, and exact planar cutoff checks).

## Reproducing checks

```bash
python verify_independent.py
pdflatex main.tex && pdflatex main.tex
```
