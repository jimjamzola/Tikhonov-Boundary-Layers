# Boundary layers and impulsive limits of Tikhonov-regularized causal controls

Jimmie Adriazola, Arizona State University

**Working manuscript, 29 November 2026.** The paper has not been peer reviewed. The section [What has not been checked](#what-has-not-been-checked) lists what I have not verified.

[Read the paper](paper/main.pdf) · [LaTeX source](paper/main.tex) · [Code](code/)

## What the paper is about

Tikhonov regularization adds $\tfrac{r_t}{2}\lVert a\rVert^2$ to a least-squares cost. When the control $a(t)$ enters a time-dependent system as a source, the state responds to the running integral $y(t)=\int_0^ta$, so the penalty on $a$ is a penalty on $y'$. The paper works this out for the one-dimensional Maxwell system with a factored control current $u(x)a(t)$ that cloaks a known source from an observation region $\mathcal O$, and it describes the optimal control as $r_t\to0$.

**The principal coefficient.** The normal operator of the problem in $y$ is a multiplication operator plus a compact operator, plus a shift for every pair of discontinuities of the profile $q=\chi_cu$ (Proposition 3.1). The multiplier is

$$m(s)=\int_{\mathcal O}\lvert q\rvert^2\,dx+\tfrac12\sum_j\lbrack q\rbrack_j^2\,\nu_j(s),$$

where $\lbrack q\rbrack_j$ is the jump of $q$ at the point $\xi_j$ and $\nu_j(s)$ is the length of the part of $\mathcal O$ that a signal from $\xi_j$ at time $s$ reaches before the end of the observation window.

**Switch-on and switch-off layers.** If the profile has at most one jump and $m$ is bounded below, the regularized $y_{r_t}$ has boundary layers of widths

$$\delta=\sqrt{r_t/m(0)},\qquad \delta_T=\sqrt{r_t/m(T_c)}$$

at the two ends of the control window, and the control converges weakly-$\ast$ to a measure with point masses at the switch-on and switch-off times (Theorem 4.2). The fidelity gap and the regularization cost are equal at leading order (Corollary 4.3).

**Echoes.** If the profile has two jumps at distance $d$ and the multiplier dominates the shift (Assumption 5.1), the limit control has further point masses on a lattice of spacing $d$. Their masses solve a tridiagonal system and decay geometrically (Lemma 5.3, Theorem 5.4), and a coupled constant-coefficient system on the fast scale gives the layer shapes (Theorem 5.5).

**Spectrum.** With at most one jump, the eigenvalues of the temporal Hessian satisfy a Weyl law with the constant $\big(\tfrac1{T_c}\int_0^{T_c}\sqrt m\big)^2$ (Proposition 6.1).

**The degenerate case.** If the profile is smooth and vanishes on $\mathcal O$, the normal operator is compact, and the regularized controls diverge when the reduced normal equations do not have a solution (Proposition 7.1).

Section 9 tests each statement by direct dense linear algebra on a switch-on cloaking problem.

## Files

| Path | Contents |
| --- | --- |
| `paper/main.pdf` | The manuscript, 30 pages |
| `paper/main.tex` | LaTeX source, with the bibliography inside the file |
| `paper/figs/` | The figures and tables as pgfplots and tabular sources, written by `code/figs.py` |
| `code/maxwell1d.py` | Characteristic solver with $\Delta x=\Delta t$, impulse response, temporal Hessian, and the formulas for $m(s)$ and the shift weight |
| `code/runs.py` | Experiment driver |
| `code/echo.py` | Two-jump analysis: predicted and measured jumps of $y_0$, the dominance margin, the fast-scale layer profiles |
| `code/joint.py` | Alternating minimization of the factored problem with gauge rebalancing (Section 10.1) |
| `code/figs.py` | Writes `paper/figs/*.tex` and prints the numbers quoted in Section 9 |
| `CITATION.cff` | Citation metadata |
| `RELEASE_NOTES.md` | Contents of each release |

## Compile the paper

```
cd paper
pdflatex main
pdflatex main
```

The figures are pgfplots sources with many coordinates, so each pass takes several seconds.

## Reproduce the computations

The code needs Python 3 with NumPy 2 and SciPy.

```
pip install -r code/requirements.txt
cd code
python3 runs.py <profile> <1/dx> [Tc] [J]
```

The profile is one of `jump`, `bump`, `smooth`, `twojump`, `twojump_bump`. Each run prints a table and writes `runs/<profile>_dx<n>_Tc<Tc>_J<J>.npz`. The runs behind the paper are

```
python3 runs.py jump 256 2.4
python3 runs.py jump 512 2.4
python3 runs.py jump 1024 2.4
python3 runs.py jump 512 2.4 0.5
python3 runs.py jump 512 2.4 2
python3 runs.py bump 256 2.4
python3 runs.py bump 512 2.4
python3 runs.py bump 1024 2.4
python3 runs.py smooth 512 2.4
python3 runs.py smooth 1024 2.4
python3 runs.py twojump_bump 512 7
python3 runs.py twojump_bump 1024 7
python3 joint.py 128 1e-4 1e-4 2.4
python3 joint.py 128 1e-3 1e-5 2.4
python3 joint.py 128 1e-3 1e-3 2.4
python3 joint.py 128 1e-4 1e-4 7
python3 figs.py ../paper
```

The runs at $\Delta t=1/256$ and $1/512$ take a few seconds each. The runs at $\Delta t=1/1024$ need about 2.5 GB of memory and one to two minutes each. `python3 echo.py runs/<file>.npz` prints the two-jump analysis for a saved run.

## What has not been checked

The paper has not been peer reviewed, and I cannot guarantee that everything in it is correct. The items below are the ones I know I have not checked.

- **The prose of this version.** Claude revised the prose on 29 November at my direction, and I have not yet reread the full text after that revision. The revision did not change any equation, label, figure or number.
- **The runs at the finest grid.** For this release Claude repeated the runs at $\Delta t=1/256$ and $1/512$, and they reproduce the corresponding rows of Tables 1 and 2. Nobody repeated the runs at $\Delta t=1/1024$, the optimization runs of Table 4 or the figures for this release.
- **Citations of theorems in books.** I have not checked the citations of specific theorems and chapters in the books of Hörmander, Halmos and Sunder, Courant and Hilbert, and Birman and Solomyak against the books.
- **The proofs.** The numerical tests of Section 9 compare the predictions with computations. They do not check the proofs.

The paper also states the limits of its results in its conclusion. The Weyl law with two jumps (Remark 6.3) is a formal derivation that the paper does not prove. The two-jump theory assumes the dominance condition (37). The mixed case in which $m$ vanishes on part of the control window is outside the theory.

Corrections and comments are welcome through the issue tracker. When you report an error, please give the statement number and the first step in question.

## Related work

The cloaking problem and the parameters of the numerical example come from H. Antil, Y. Owusu-Agyemang, R. Khandelwal, J. Adriazola and D. Ridzal, *Structure-preserving optimal control of Maxwell's equations with applications to source cloaking*, [arXiv:2605.00212](https://arxiv.org/abs/2605.00212). The exactly solvable model problem of Section 8 is from J. Adriazola, *On the role of Tikhonov regularizations in standard optimization problems*, [arXiv:2207.01139](https://arxiv.org/abs/2207.01139).

## How to cite

```bibtex
@unpublished{Adriazola2026TikhonovLayers,
  author = {Adriazola, Jimmie},
  title  = {Boundary layers and impulsive limits of {T}ikhonov-regularized causal controls},
  year   = {2026},
  note   = {Working manuscript, 29 November 2026},
  url    = {https://github.com/jimjamzola/Tikhonov-Boundary-Layers}
}
```

## License

The manuscript and the code are released under the [Creative Commons Attribution 4.0 International License](LICENSE).

## Contact

Jimmie Adriazola, School of Mathematical and Statistical Sciences, Arizona State University. `jimmie.adriazola@asu.edu`
