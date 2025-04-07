# Network Meta Analysis

## Goal of the project

Applying bayesian meta-analysis framework developed for clinical trials (Dias, S. (Wiley, 2018)) to relative binding free energy networks.

[x] [Explore bibliography](#bibliography)\
[ ] [Porting some OpenBUGS meta-analysis to PyMC5](#porting-openbugs-meta-analysis-to-pymc5) to (i) get to know how to use PyMC and (ii) have a deeper practical understanding of meta-analysis\
[ ] comparison with frequentist MLE methods



## Learnings about windows development
I normally develop on Linux, but pymc calculations are expensive and I wanted speed these up with my gaming laptop hardware, which "unfortunately" runs on windows 11. I did not want to mess it up with dual boot or virtual machines as I've managed several times in the past to ruin my gaming experience due to these setups. Moreover, it seems like the NMA community is on windows, especially the [OpenBUGS](https://en.wikipedia.org/wiki/OpenBUGS) community which this work is heavily inspired on. Also I was just curious to see how it's like to develop on windows.

Learnings (if any):

- 


## Python environment
- Installed miniconda following the [online documentation](https://www.anaconda.com/docs/getting-started/miniconda/install#quickstart-install-instructions):
```
curl https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe -o .\miniconda.exe
# did not work: `start /wait "" .\miniconda.exe /S`, changed to:
Start-Process -Wait -FilePath ".\miniconda.exe" -ArgumentList "/S"
del .\miniconda.exe
```
- Created my pymc env with [JAX backend](https://www.pymc.io/projects/docs/en/stable/installation.html):
`conda create -n pymc_env -c conda-forge "pymc>=5" numpyro python=3.11 ipykernel ipywidgets`
- Environment saved with: `pip list --format=freeze > requirements.txt`

## Porting OpenBUGS meta-analysis to PyMC5

### Meta-analysis of 22 trials of beta-blockers
[notebook](./beta_blockers_aflaxman.ipynb)

## Bibliography
<a id="Dias book"></a>
- Dias, S. Network Meta-Analysis for Decision Making. (Wiley, Hoboken, NJ, 2018).

<a id="Dias TD2"></a>
- Dias, S., Welton, N.J., Sutton, A.J. & Ades, A.E. NICE DSU Technical Support Document 2: A Generalised Linear Modelling Framework for Pairwise and Network Meta-Analysis of Randomised Controlled Trials. 2011; last updated September 2016; available from http://www.nicedsu.org.uk

<a id="aflaxman beta"></a>
- Code from Abraham Flaxman porting OpenBUGS blocker meta-analysis of 22 trials of beta-blockers to PyMC2: https://github.com/aflaxman/pymc-examples/blob/master/blockers_bayesian_meta-analysis.ipynb

