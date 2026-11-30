# Network Meta-Analysis

## Goal of the project

Applying [Bayesian meta-analysis framework developed for clinical trials](#dias-book) to relative binding free energy networks.

- [x] [Explore bibliography](#bibliography)
- [x] [Porting some WinBUGS meta-analysis to PyMC5](#porting-winbugs-meta-analysis-to-pymc5) to (i) get to know how to use PyMC and (ii) have a deeper practical understanding of meta-analysis
- [ ] Apply to RBFE


## Python environment
Managed by `uv` (Python 3.11), use the `uv.lock` file for reproducibility:

```bash
uv sync  # create .venv with the locked dependencies
```

Then open `notebooks/beta_blockers.ipynb` in your editor and select the `.venv` Python environment as the Jupyter kernel.

## Repository layout

- `notebooks/beta_blockers.ipynb`: PyMC port of the beta-blockers meta-analysis (see below).
- `notebooks/posterior_equivalence.py`: bootstrap test of whether two posterior samples are indistinguishable, used to compare PyMC with WinBUGS.
- `data/beta_blockers/`: trial data (`beta_blockers.csv`) and, in `winbugs/`, the WinBUGS posterior chains (`d_chain_*.txt`: mean treatment effect, `sd_chain_*.txt`: between-trial standard deviation).
- `data/beta_blockers/pymc_draws.csv`: draws saved by the notebook's last cell (mean effect, between-trial SD, trial 1 effect, divergence flags) for its three PyMC runs.
- `data/beta_blockers/trace_main.nc`, `trace_centered.nc`, `trace_non_centered_default.nc`: full posteriors of the same three runs (ArviZ NetCDF, without the deterministics `p_treatment`, `p_control`, `relative_effect`); the main run also holds its posterior predictive draws. Load with `az.from_netcdf(...)`.
- `scripts/plot_figures.py`: funnel, posterior and bootstrap figures, drawn from the saved draws and the WinBUGS chains without re-sampling.
- `docs/`: the accompanying article, served by GitHub Pages at <https://jerem2401.github.io/network-meta-analysis-project/>.

## Porting WinBUGS meta-analysis to PyMC5

### [Meta-analysis of 22 trials of beta-blockers](./notebooks/beta_blockers.ipynb)

Reproduces with PyMC the random-effects meta-analysis of 22 trials of beta-blockers to prevent mortality after myocardial infarction (section 2.1 of [NICE DSU TSD2](#dias-tsd2)): binomial likelihood, logit link, normal random effects, and the priors of the published WinBUGS code.

- **Model**: non-centered parametrization of the random effects and `target_accept=0.99`, which remove the divergences of the centered version. The notebook's appendix explains why, using the Hessian of the posterior.
- **Validation**: divergence, R-hat, ESS and BFMI checks, posterior predictive check, trace and pair plots.
- **Comparison with WinBUGS**: the posterior summaries agree (mean treatment effect −0.250 vs −0.248 on the log odds ratio scale, between-trial standard deviation 0.134 vs 0.140). A bootstrap test finds the mean treatment effect indistinguishable at WinBUGS' Monte Carlo precision. For the between-trial standard deviation the comparison is borderline (it depends on the PyMC seed, see the notebook's appendix 3) and inconclusive for the probability mass near σ = 0, both limited by WinBUGS' ~470 effective draws of σ.

## Bibliography

### Network meta-analysis

<a id="dias-book"></a>
- Dias, S., Ades, A.E., Welton, N.J., Jansen, J.P. & Sutton, A.J. Network Meta-Analysis for Decision-Making. Wiley (2018). https://doi.org/10.1002/9781118951651
<a id="dias-tsd2"></a>
- Dias, S., Welton, N.J., Sutton, A.J. & Ades, A.E. NICE DSU Technical Support Document 2: A Generalised Linear Modelling Framework for Pairwise and Network Meta-Analysis of Randomised Controlled Trials. 2011; last updated September 2016. https://www.ncbi.nlm.nih.gov/books/NBK310366/ (also available from http://www.nicedsu.org.uk)
- University of Sheffield, NICE DSU. WinBUGS code for TSD2 (file `TSD2-1aRE_Bi_logit_pair.odc`). https://sheffield.ac.uk/media/34177/download?attachment
- Code from Abraham Flaxman porting OpenBUGS blocker meta-analysis of 22 trials of beta-blockers to PyMC2: https://github.com/aflaxman/pymc-examples/blob/master/blockers_bayesian_meta-analysis.ipynb

### Bayesian inference and MCMC

- Betancourt, M. & Girolami, M. Hamiltonian Monte Carlo for Hierarchical Models. arXiv (2013). https://arxiv.org/abs/1312.0906
- Neal, R.M. MCMC Using Hamiltonian Dynamics. In: Handbook of Markov Chain Monte Carlo, ch. 5. Chapman & Hall/CRC (2011). https://arxiv.org/abs/1206.1901
- Betancourt, M. A Conceptual Introduction to Hamiltonian Monte Carlo. arXiv (2017). https://arxiv.org/abs/1701.02434
- Hoffman, M.D. & Gelman, A. The No-U-Turn Sampler: Adaptively Setting Path Lengths in Hamiltonian Monte Carlo. Journal of Machine Learning Research 15, 1593–1623 (2014). https://www.jmlr.org/papers/volume15/hoffman14a/hoffman14a.pdf
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. & Bürkner, P.-C. Rank-Normalization, Folding, and Localization: An Improved R̂ for Assessing Convergence of MCMC (with Discussion). Bayesian Analysis 16(2), 667–718 (2021). https://doi.org/10.1214/20-BA1221
- Arroyuelo, A. Diagnosing Biased Inference with Divergences. In: PyMC Examples, PyMC Team. https://doi.org/10.5281/zenodo.5654871
- PyMC Developers. pymc.NUTS documentation (v5.9.1). https://www.pymc.io/projects/docs/en/v5.9.1/api/generated/pymc.NUTS.html
- Stan Development Team. Stan User's Guide, Posterior predictive checks: posterior p-values. https://mc-stan.org/docs/stan-users-guide/posterior-predictive-checks.html#posterior-p-values

### Equivalence testing and bootstrap

- Etz, A. et al. The HDI + ROPE decision rule is logically incoherent but we can fix it. Psychological Methods (2024). https://par.nsf.gov/biblio/10562001
- Efron, B. & Tibshirani, R.J. An Introduction to the Bootstrap. Chapman & Hall/CRC (1993).

## License

MIT, see [LICENSE](./LICENSE).
