# Goal of this notebook
The goal is to get deeper understanding of NMA by reproducing with pymc the WinBUGS meta-analysis of 22 trials of beta-blockers described in [Dias, S. NICE DSU technical document 2](https://www.ncbi.nlm.nih.gov/books/NBK310366/) [1].

[1] Dias, S., Welton, N.J., Sutton, A.J. & Ades, A.E. NICE DSU Technical Support Document 2: A Generalised Linear Modelling Framework for Pairwise and Network Meta-Analysis of Randomised Controlled Trials. 2011; last updated September 2016; available from http://www.nicedsu.org.uk


```python
import pandas as pd
import pymc as pm
import arviz as az
import numpy as np
import matplotlib.pyplot as plt
import math
from scipy.stats import wasserstein_distance
from typing import NamedTuple
from numpy.random import Generator
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict
import itertools

FloatArray = npt.NDArray[np.floating]

```

### I - Load data


```python
# Data can be found in the link referenced in the first cell (paragraph 2.1)
data = pd.read_csv("./data/beta_blockers.csv")

data.rename(columns={"nbr_of_events_ri1": "r_control",
                     "nbr_of_events_ri2": "r_treatment",
                     "nbr_of_patients_ni1": "n_control",
                     "nbr_of_patients_ni2": "n_treatment",
                     "study_number": "trial"},
                     inplace=True)

n_trials = data.shape[0]

print(f"The present data contains {n_trials} trials comparing beta blockers treatment vs control (no treatment) to prevent mortality after myocardial infarction.")
data
```

    The present data contains 22 trials comparing beta blockers treatment vs control (no treatment) to prevent mortality after myocardial infarction.





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>trial</th>
      <th>r_control</th>
      <th>n_control</th>
      <th>r_treatment</th>
      <th>n_treatment</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>3</td>
      <td>39</td>
      <td>3</td>
      <td>38</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>14</td>
      <td>116</td>
      <td>7</td>
      <td>114</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>11</td>
      <td>93</td>
      <td>5</td>
      <td>69</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>127</td>
      <td>1520</td>
      <td>102</td>
      <td>1533</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>27</td>
      <td>365</td>
      <td>28</td>
      <td>355</td>
    </tr>
    <tr>
      <th>5</th>
      <td>6</td>
      <td>6</td>
      <td>52</td>
      <td>4</td>
      <td>59</td>
    </tr>
    <tr>
      <th>6</th>
      <td>7</td>
      <td>152</td>
      <td>939</td>
      <td>98</td>
      <td>945</td>
    </tr>
    <tr>
      <th>7</th>
      <td>8</td>
      <td>48</td>
      <td>471</td>
      <td>60</td>
      <td>632</td>
    </tr>
    <tr>
      <th>8</th>
      <td>9</td>
      <td>37</td>
      <td>282</td>
      <td>25</td>
      <td>278</td>
    </tr>
    <tr>
      <th>9</th>
      <td>10</td>
      <td>188</td>
      <td>1921</td>
      <td>138</td>
      <td>1916</td>
    </tr>
    <tr>
      <th>10</th>
      <td>11</td>
      <td>52</td>
      <td>583</td>
      <td>64</td>
      <td>873</td>
    </tr>
    <tr>
      <th>11</th>
      <td>12</td>
      <td>47</td>
      <td>266</td>
      <td>45</td>
      <td>263</td>
    </tr>
    <tr>
      <th>12</th>
      <td>13</td>
      <td>16</td>
      <td>293</td>
      <td>9</td>
      <td>291</td>
    </tr>
    <tr>
      <th>13</th>
      <td>14</td>
      <td>45</td>
      <td>883</td>
      <td>57</td>
      <td>858</td>
    </tr>
    <tr>
      <th>14</th>
      <td>15</td>
      <td>31</td>
      <td>147</td>
      <td>25</td>
      <td>154</td>
    </tr>
    <tr>
      <th>15</th>
      <td>16</td>
      <td>38</td>
      <td>213</td>
      <td>33</td>
      <td>207</td>
    </tr>
    <tr>
      <th>16</th>
      <td>17</td>
      <td>12</td>
      <td>122</td>
      <td>28</td>
      <td>251</td>
    </tr>
    <tr>
      <th>17</th>
      <td>18</td>
      <td>6</td>
      <td>154</td>
      <td>8</td>
      <td>151</td>
    </tr>
    <tr>
      <th>18</th>
      <td>19</td>
      <td>3</td>
      <td>134</td>
      <td>6</td>
      <td>174</td>
    </tr>
    <tr>
      <th>19</th>
      <td>20</td>
      <td>40</td>
      <td>218</td>
      <td>32</td>
      <td>209</td>
    </tr>
    <tr>
      <th>20</th>
      <td>21</td>
      <td>43</td>
      <td>364</td>
      <td>27</td>
      <td>391</td>
    </tr>
    <tr>
      <th>21</th>
      <td>22</td>
      <td>39</td>
      <td>674</td>
      <td>22</td>
      <td>680</td>
    </tr>
  </tbody>
</table>
</div>



#### Data description

We refer to the link referenced in the first cell (paragraph 2.1) for in depth description. In short:
- the data contains i=22 trials comparing beta blockers treatment vs control (no treatment) to prevent mortality after myocardial infarction.
- we have here only k=2 arms (control and treatment).

### II - NMA modelling

We define $r_{ik}$ as the nbr. of death / nbr. of patient for trial i in arm k. We assume that $r_{ik}$ follows a binomial distribution:

$$r_{ik} \sim \text{Bin}(p_{ik},n_{ik})$$

$p_{ik}$ = probability of death in trial i in arm k.\
$n_{ik}$ = nbr. of patients in trial i in arm k.

We use the logit link function to map the probabilities $p_{ik}$ into a continuous measure:

$$\text{logit}(p_{ik}) = d_{i}+\delta_{i,1k}$$

$d_{i}$ is the trial specific baselines, representing the log-odds of the outcome in the "control" treatment, and $\delta_{i,1k}$ are the trial‐specific log odds ratios (LORs) of an event on the treatment in arm k compared with the treatment in arm 1 (which in this case is always treatment 1), which can take any value between plus and minus infinities (appendix 1. verifies that the above match the standard defition of the logit function)

We assume the relative effects follow a normal distribution:

$$\delta_{i,1k} \sim N(d_{i1, ik}, \sigma^2)$$

$d_{i1, ik}$ is the mean effect of treatment k in trial i relative to the reference treatment 1, $\sigma^2$ is the between-trial variability of the treatment effects.


```python
with pm.Model() as model:
    # I - Priors
    # for choice of prior see:
    # NICE DSU TECHNICAL SUPPORT DOCUMENT 2 p39, Network Meta‐Analysis for Decision-Making p149

    d = pm.Normal("mean_treatment_effect", mu=0, sigma=100)
    sigma = pm.Uniform("between_trial_variability", lower=0, upper=5)
    # improve convergence (see appendix 2.)
    z = pm.Normal("z", 0, 1, shape=n_trials)
    mu = pm.Normal("trial_specific_baseline", mu=0, sigma=100, shape=n_trials)
    # improve convergence (see appendix 2.)
    delta = pm.Deterministic("relative_effect", d + sigma * z)

    # II - Likelihoods

    p_treatment = pm.Deterministic(name='p_treatment', var=pm.math.invlogit(mu + delta))
    p_control = pm.Deterministic(name='p_control', var=pm.math.invlogit(mu))


    r_control_obs = pm.Binomial("r_control", 
                                 n=data['n_control'].values,
                                 p=p_control,
                                 observed=data['r_control'].values)
    r_treatment_obs = pm.Binomial("r_treatment",
                                   n=data['n_treatment'].values,
                                   p=p_treatment,
                                   observed=data['r_treatment'].values)


    # III - Posterior sampling

    trace = pm.sample(2000, tune=1000, random_seed=42, 
                            return_inferencedata=True, progressbar=True,
                            # improve convergence (see appendix 2.)
                            target_accept=0.95)
    
    ppc = pm.sample_posterior_predictive(
        trace,
        random_seed=42
    )
```

    Initializing NUTS using jitter+adapt_diag...
    Multiprocess sampling (4 chains in 4 jobs)
    NUTS: [mean_treatment_effect, between_trial_variability, z, trial_specific_baseline]



    Output()



<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"></pre>



    Sampling 4 chains for 1_000 tune and 2_000 draw iterations (4_000 + 8_000 draws total) took 9 seconds.
    Sampling: [r_control, r_treatment]



    Output()



<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"></pre>



### III. Model validation

#### 1. Posterior sampling validation


```python
def validate_posterior_sampling(trace: az.InferenceData) -> None:
    """Make typical diagnostics to check Bayesian Monte Carlo models"""
    divergence_number =trace.sample_stats.diverging.sum().item()
    if  divergence_number != 0:
        raise RuntimeError(f"Divergences found in the trace, number of divergences: {divergence_number}")
    # Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. & Bürkner, P.-C. Rank-Normalization, Folding, and Localization: An Improved Rˆ for Assessing Convergence of MCMC (with Discussion). Bayesian Anal. 16, (2021).
    if not (az.rhat(trace) < 1.01).all():
        raise RuntimeError("Chains did not converge (r_hat >= 1.01)")
    # Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. & Bürkner, P.-C. Rank-Normalization, Folding, and Localization: An Improved Rˆ for Assessing Convergence of MCMC (with Discussion). Bayesian Anal. 16, (2021).
    if not ((az.ess(trace, method="bulk") > 400).all() and (az.ess(trace, method="tail") > 400).all()):
        raise RuntimeError("Estimated independant samples size is too small (ess_bulk or ess_tail <= 100 for each individual chain)")
    # Betancourt, M. A Conceptual Introduction to Hamiltonian Monte Carlo. arXiv.org https://arxiv.org/abs/1701.02434v2 (2017).
    # use az.plot_energy(trace) for visualization
    if np.min(az.bfmi(trace)) <= 0.3:
        raise RuntimeError("BFMI too low (<= 0.3)")
    print("Posterior sampling diagnostics are valid.")

validate_posterior_sampling(trace)
```

    Posterior sampling diagnostics are valid.


#### 2. Posterior predictive check


```python
# observed data for treatment effect
rt_obs = data['r_treatment'].to_numpy()
# sampled data for treatment effect using the posterior model
rt_rep = ppc.posterior_predictive["r_treatment"].values
print(f"We have {rt_rep.shape[1]} posterior samples per chain, {rt_rep.shape[2]} trials, and {rt_rep.shape[0]} MC chains in total.")

# the chosen statistic for the ppc is the mean, this could be challenged and complemented
mean_rt_obs_over_trials = np.mean(rt_obs)
mean_rep_over_trials = np.mean(rt_rep, axis=2)

# posterior pedictive probability, proportion of simulated treatment effect mean from our model that is greater than the one from the observed data
ppp = np.mean(mean_rep_over_trials >= mean_rt_obs_over_trials)

# if our model is correct, the ppp should be close (poorly defined) to 0.5, https://mc-stan.org/docs/stan-users-guide/posterior-predictive-checks.html#posterior-p-values
if ppp > 0.4 and ppp < 0.6:
    print("The ppp is close to 0.5, our model is not properly calibrated")
else:
    print("The ppp is NOT close to 0.5, our model is properly calibrated")
```

    We have 2000 posterior samples per chain, 22 trials, and 4 MC chains in total.
    The ppp is close to 0.5, our model is not properly calibrated


#### 3. Visual diagnostics


```python
# Left column: marginal posterior distribution for each parameter for each chain, right column: time series for each parameter for each chain.
# Both plot types allow to check for stationary sampling and mixing between chains.
az.plot_trace(trace)

# Plot joint posterior distributions of pairs of parameters. Here we only plot the problematic pairs that create funnel-shape joint posterior.
# Any divergence would be plotted as orange dots. If divergences are locallized this suggests problematic geometry whereas dispersed suggests tuning issues (e.g. integrator step size)
# Limitations: lot of pairs when many parameters, funnel of dimension > 2 not visible
fig, axes = plt.subplots(4, 6, figsize=(20, 12))
for i, ax in zip(range(22), axes.flat):
    az.plot_pair(trace, var_names=['relative_effect', 'between_trial_variability'],
                 coords={'relative_effect_dim_0': [i]}, divergences=True, ax=ax)
plt.tight_layout()

```


    
![png](beta_blockers_files/beta_blockers_13_0.png)
    



    
![png](beta_blockers_files/beta_blockers_13_1.png)
    



```python
pm.model_to_graphviz(model=model)
```




    
![svg](beta_blockers_files/beta_blockers_14_0.svg)
    



### IV. Comparison to WinBUGS results

We've ran WinBUGS 1.4.3 with inputs `TSD2-1aRE_Bi_logit_pair.odc` provided by the Sheffield University at `https://sheffield.ac.uk/media/34177/download?attachment` to obtain the posterior distributions of the mean treatment effect and between trial variability. These distributions are loaded and compared to ours in the cells bellow.

##### 3.a. Gathering data


```python
# winbugs samples for mean treatment effect and between trial variability (3 chains)
winbugs_t_eff = []
winbugs_sigma_eff = []
for chain in ["1", "2", "3"]:
    # remove 10000 burn-in samples as described in the referenced document
    winbugs_t_eff_chain = np.loadtxt(f'/home/jerem/Downloads/d_chain_{chain}.txt')[10000:, 1]
    winbugs_sigma_eff_chain = np.loadtxt(f'/home/jerem/Downloads/sd_chain_{chain}.txt')[10000:, 1]
    winbugs_t_eff.append(winbugs_t_eff_chain)
    winbugs_sigma_eff.append(winbugs_sigma_eff_chain)
winbugs_t_eff = np.array(winbugs_t_eff)
winbugs_sigma_eff = np.array(winbugs_sigma_eff)

pymc_t_eff = trace.posterior["mean_treatment_effect"].values
pymc_sigma_eff = trace.posterior["between_trial_variability"].values
```

##### 3.b Visual comparison of distributions and summary statistics


```python
fig, ax = plt.subplots(1, 2)

ax[0].hist(pymc_t_eff.flatten(), bins=100, density=True, alpha=.4, label="PyMC mean treatment effect")
ax[0].hist(winbugs_t_eff.flatten(), bins=100, density=True, alpha=.4, label="WinBUGS mean treatment effect")
ax[0].legend(loc="lower center", bbox_to_anchor=(0.35, -0.25))

ax[1].hist(pymc_sigma_eff.flatten(), bins=100, density=True, alpha=.4, label="PyMC between trial variability")
ax[1].hist(winbugs_sigma_eff.flatten(), bins=100, density=True, alpha=.4, label="WinBUGS between trial variability")
ax[1].legend(loc="lower center", bbox_to_anchor=(0.6, -0.25))

fig.suptitle("PyMC vs WinBUGS posterior distributions")
plt.show()

combined_data = pd.concat([
    az.summary(trace, var_names=["mean_treatment_effect"]),
    az.summary(az.from_dict({"winbugs_mean_treatment_effect": winbugs_t_eff})),
    az.summary(trace, var_names=["between_trial_variability"]),
    az.summary(az.from_dict({"winbugs_between_trial_variability": winbugs_sigma_eff}))
])
display(combined_data)
```


    
![png](beta_blockers_files/beta_blockers_19_0.png)
    



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>mean</th>
      <th>sd</th>
      <th>hdi_3%</th>
      <th>hdi_97%</th>
      <th>mcse_mean</th>
      <th>mcse_sd</th>
      <th>ess_bulk</th>
      <th>ess_tail</th>
      <th>r_hat</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>mean_treatment_effect</th>
      <td>-0.249</td>
      <td>0.064</td>
      <td>-0.368</td>
      <td>-0.128</td>
      <td>0.001</td>
      <td>0.001</td>
      <td>6478.0</td>
      <td>4990.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>winbugs_mean_treatment_effect</th>
      <td>-0.248</td>
      <td>0.066</td>
      <td>-0.371</td>
      <td>-0.123</td>
      <td>0.002</td>
      <td>0.001</td>
      <td>1837.0</td>
      <td>6470.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>between_trial_variability</th>
      <td>0.133</td>
      <td>0.081</td>
      <td>0.000</td>
      <td>0.267</td>
      <td>0.002</td>
      <td>0.001</td>
      <td>2117.0</td>
      <td>3120.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>winbugs_between_trial_variability</th>
      <td>0.140</td>
      <td>0.081</td>
      <td>0.000</td>
      <td>0.275</td>
      <td>0.003</td>
      <td>0.001</td>
      <td>577.0</td>
      <td>470.0</td>
      <td>1.0</td>
    </tr>
  </tbody>
</table>
</div>


##### 3.c Comparison through R-hat

R-hat is usually used to compare variance within and between chain variances, for chains originated from a single model, to evaluate mixing/convergence between chains. Instead, we'll use R-hat here as a metric to evaluate if variance within each model chains (WinBUGS or PyMC) are similar to variance between chains of different models. The idea here is that if the 2 models produced similar posteriors, the chains originated from the different models should be inditinguishable from one another.


```python
def rhat_between_methods(x_chains: np.array, y_chains) -> float:
    """Compute R-hat between chains from different methods"""
    concatenated_x_chains = np.concatenate(x_chains)
    concatenated_y_chains = np.concatenate(y_chains)
    # make equal size of samples (required by r-hat, do it here with arbitrary sample truncation, ideally we would use bootstrapping as in the next sections)
    min_sample_size = min(x_chains.size, y_chains.size)
    combined_chains = az.convert_to_inference_data(
        np.stack([concatenated_x_chains[:min_sample_size], concatenated_y_chains[:min_sample_size]])
    )
    return az.rhat(combined_chains)

rhat_t_eff = rhat_between_methods(pymc_t_eff, winbugs_t_eff)
rhat_sigma = rhat_between_methods(pymc_sigma_eff, winbugs_sigma_eff)

if rhat_t_eff < 1.01 and rhat_sigma < 1.01:
    print(f"Inter- and intra-chains variance are similar, indicating our PyMC posterior variances are matching with WinBUGS'.")
else:
    print(f"Inter- and intra-chains variance are similar, indicating our PyMC posterior variances are NOT matching with WinBUGS'.")
```

    Inter- and intra-chains variance are similar, indicating our PyMC posterior variances are matching with WinBUGS'.


##### 3.a Load uncorrelated samples of posterior from our model and WinBUGS'

The posterior landscape is sampled by using the gradient of the Hamiltonian with respect to the current position, therefore samples are auto-correlated by design. Using the correlated samples would underestimate confidence intervals and penalize smaller more auto-correlated chains, we therefore decided to use uncorrelated samples for our comparison. 


```python
def remove_correlated_samples(samples: np.array, effective_sample_size: float) -> np.array:
    """Remove correlated samples based on effective sample size.

    Args:
        samples: sample array of shape chain x chain_samples
        effective_sample_size: number of estimated uncorrelated samples
    
    Returns:
        Estimate of uncorrelated input chains
    """
    auto_correlation_time = math.ceil(samples.size / effective_sample_size)
    return np.array([chain[::auto_correlation_time] for chain in samples])

# get number of uncorrelated samples in winbugs and pymc samples
winbugs_t_eff_ess = az.ess(winbugs_t_eff, method="tail")
winbugs_sigma_eff_ess = az.ess(winbugs_sigma_eff, method="tail")
pymc_t_eff_ess = az.ess(trace, method="tail", var_names=["mean_treatment_effect"])["mean_treatment_effect"].values
pymc_sigma_eff_ess = az.ess(trace, method="tail", var_names=["between_trial_variability"])["between_trial_variability"].values

# get uncorrelated samples
uncorr_winbugs_t_eff = remove_correlated_samples(winbugs_t_eff, winbugs_t_eff_ess)
uncorr_winbugs_sigma_eff = remove_correlated_samples(winbugs_sigma_eff, winbugs_sigma_eff_ess)
uncorr_pymc_t_eff = remove_correlated_samples(pymc_t_eff, pymc_t_eff_ess)
uncorr_pymc_sigma_eff =  remove_correlated_samples(pymc_sigma_eff, pymc_sigma_eff_ess)

# logs
print(f"Percentage of uncorrelated samples wrt original samples:\
\n    winbugs mean treatment effect: {100*uncorr_winbugs_t_eff.size/winbugs_t_eff.size}%\
\n    winbugs between trial variability: {100*uncorr_winbugs_sigma_eff.size/winbugs_sigma_eff.size}%\
\n    pymc between trial variability: {100*uncorr_pymc_t_eff.size/pymc_t_eff.size}%\
\n    pymc between trial variability: {100*uncorr_pymc_sigma_eff.size/pymc_sigma_eff.size}%")
print(uncorr_winbugs_t_eff.size, uncorr_winbugs_sigma_eff.size, uncorr_pymc_t_eff.size, uncorr_pymc_sigma_eff.size)
```

    Percentage of uncorrelated samples wrt original samples:
        winbugs mean treatment effect: 20.0%
        winbugs between trial variability: 1.57%
        pymc between trial variability: 50.0%
        pymc between trial variability: 33.35%
    6000 471 4000 2668


Auto-correlation is ~1.5x higher in WinBUGS' samples compared to our pymc's. This suggests that WinBUGS model is less efficient than our pymc model at sampling the posterior, which is not surprising considering that (i) the WinBUGS model uses centered-sigma parameter whereas our pymc model uses a non-centered-sigma parameter (see appendix 2. for details), and (ii) WinBUGS samplers (mainly Gibbs) update one parameter at a time as opposed to the HMC-NUTS sampler used in our pymc model which uses gradients wrt all parameters to explore the posterior landscape.


```python
"""
Test whether two independently-sampled posterior distributions
(method_a vs method_b) are practically equivalent, using:
  - One or more user-selected Metric classes (Wasserstein, a custom
    boundary-concentration metric, or your own subclass) as
    shape-comparison statistics
  - Bootstrap resampling (draw-level, on already-uncorrelated samples)
    to get a sampling distribution for each metric: observed
    (method_a vs method_b) and null (method_a vs itself)
  - A ROPE calibrated from method_a's own resampling noise (not an
    arbitrary threshold), with individually overridable bounds where
    domain knowledge is available (e.g. non-negative metrics)
  - A quantile-based CI (not HDI) for the final decision, per Etz et al.
    2024 ("HDI+ROPE is incoherent")

Inputs are assumed already uncorrelated (~iid) draws -- do your own
decorrelation upstream before calling compare_methods.

Null construction: null = method_a vs itself (split into two halves,
resampled to the same (n_a, n_b) target sizes used in the observed
comparison). This answers "does method_b reproduce method_a, within
method_a's own achievable precision" -- appropriate when method_a is
treated as the reference. State which question you're asking (e.g. in
accompanying markdown/notes) since this construction is NOT symmetric:
swapping which array is "method_a" changes the ROPE.

Adding a new metric: subclass Metric, override compute(), pass an
instance in the `metrics` list. No other code needs to change.
"""

from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from numpy.random import Generator
from pydantic import BaseModel, ConfigDict
from scipy.stats import wasserstein_distance

FloatArray = npt.NDArray[np.floating]


# --------------------------------------------------------------- metrics --
class Metric(BaseModel):
    """Base class for a two-sample comparison statistic. Subclass and
    override compute() to add a new metric -- everything else in the
    script (bootstrap, null, ROPE+CI decision) works generically over
    whatever metrics are passed in."""

    name: str
    model_config = ConfigDict(arbitrary_types_allowed=True)

    def compute(self, x: FloatArray, y: FloatArray) -> float:
        """Compute this metric's discrepancy statistic between two samples.

        Args:
            x: First sample.
            y: Second sample.

        Returns:
            A non-negative discrepancy value (unless a subclass documents
            otherwise -- see rope_ci_decision's rope_lower/rope_upper
            overrides for how to handle signed metrics).
        """
        raise NotImplementedError


class WassersteinMetric(Metric):
    name: str = "wasserstein"

    def compute(self, x: FloatArray, y: FloatArray) -> float:
        return float(wasserstein_distance(x, y))


class LowerBoundaryConcentrationDifference(Metric):
    """Difference in how much probability mass sits in a given interval
    [integrate_from, integrate_to], measured as the average empirical
    CDF value over that interval. Useful for parameters bounded near a
    boundary (e.g. a variance/scale parameter near 0), where you want a
    targeted diagnostic for boundary pile-up rather than a general
    shape-difference statistic.

    Computed in closed form (exact, O(n log n) via sorting) as the
    analytic integral of a step function -- this is NOT an
    approximation, so there is no accuracy/speed benefit to routing it
    through a general-purpose CDF/quadrature library instead.
    """

    name: str = "lower_boundary_concentration_difference"
    integrate_from: float
    integrate_to: float

    def boundary_concentration_index(self, distribution: FloatArray) -> float:
        """Average empirical CDF value over [integrate_from, integrate_to].

        Args:
            distribution: Sample to compute the index for.

        Returns:
            (1/(b-a)) * integral_a^b F(t) dt, where F is the empirical
            CDF of `distribution`, a = integrate_from, b = integrate_to.
            Computed via the closed-form per-point decomposition
            integral_a^b F(t) dt = (1/n) * sum_i max(0, b - max(a, x_i)).
        """
        a, b = self.integrate_from, self.integrate_to
        width = b - a
        contributions = np.clip(b - np.clip(distribution, a, None), 0, None)
        area = np.sum(contributions) / len(distribution)
        return area / width

    def compute(self, x: FloatArray, y: FloatArray) -> float:
        return abs(
            self.boundary_concentration_index(x) - self.boundary_concentration_index(y)
        )


DEFAULT_METRICS: list[Metric] = [WassersteinMetric()]


# -------------------------------------------------------------- decision --
class StatResult(NamedTuple):
    rope: tuple[float, float]
    ci: tuple[float, float]
    decision: str


def bootstrap_stats(
    x: FloatArray,
    y: FloatArray,
    metrics: list[Metric],
    n_boot: int,
    rng: Generator,
    n_target_x: int | None = None,
    n_target_y: int | None = None,
) -> dict[str, FloatArray]:
    """Repeatedly resample (with replacement) from x and y and compute
    every metric in `metrics` each time.

    n_target_x / n_target_y default to len(x) / len(y) (standard
    bootstrap: each group resampled at its own natural size). They can
    be overridden -- e.g. to make a null comparison mimic the size
    structure of a different observed comparison -- since resampling
    with replacement supports any target size regardless of pool size.

    Args:
        x: First pool to resample from.
        y: Second pool to resample from.
        metrics: Metrics to evaluate on each resample pair.
        n_boot: Number of bootstrap iterations.
        rng: Random generator (single shared stream -- see module docs
            on determinism: one rng is created per compare_methods()
            call and used sequentially throughout, so results are fully
            reproducible given the same seed).
        n_target_x: Resample size for x; defaults to len(x).
        n_target_y: Resample size for y; defaults to len(y).

    Returns:
        Dict mapping each metric's name to an array of length n_boot
        containing that metric's value on each resample pair.
    """
    if n_target_x is None:
        n_target_x = len(x)
    if n_target_y is None:
        n_target_y = len(y)

    vals = {m.name: np.empty(n_boot) for m in metrics}
    for i in range(n_boot):
        x_sample = rng.choice(x, size=n_target_x, replace=True)
        y_sample = rng.choice(y, size=n_target_y, replace=True)
        for m in metrics:
            vals[m.name][i] = m.compute(x_sample, y_sample)
    return vals


def quantile_interval(values: FloatArray, level: float) -> tuple[float, float]:
    """Central (100*level)% quantile interval of `values`.

    Args:
        values: Sample to compute the interval from.
        level: Central probability mass to include, e.g. 0.90 for a
            90% interval (5th to 95th percentile).

    Returns:
        (lower, upper) quantile bounds.
    """
    alpha = 1 - level
    lower = float(np.percentile(values, 100 * alpha / 2))
    upper = float(np.percentile(values, 100 * (1 - alpha / 2)))
    return lower, upper


def rope_ci_decision(
    obs_vals: FloatArray,
    null_vals: FloatArray,
    ci_level: float = 0.90,
    rope_pct: float = 95,
    rope_lower: float | None = None,
    rope_upper: float | None = None,
) -> StatResult:
    """Decide equivalence by comparing a CI (from obs_vals) against a
    ROPE (from null_vals). Both bounds are quantile-based (never
    density/HDI) -- that is the dimension of consistency that matters,
    per Etz et al. 2024.

    ROPE defaults to the central rope_pct% quantile interval of
    null_vals (rope_pct given as a percentage, e.g. 95 -> central 95%,
    i.e. 2.5th to 97.5th percentile), i.e. the general, metric-agnostic
    case. Either bound can be overridden with domain knowledge -- e.g. non-negative distance
    metrics (Wasserstein, the boundary-concentration metric here) have
    a true domain floor at 0, which is a principled constraint, not a
    data-fit quantile (a data-driven lower bound would jitter above 0
    purely from noise, penalizing observed distances that happen to be
    even smaller than typical null noise -- which should count as MORE
    evidence of equivalence, not less; verified empirically in earlier
    testing). compare_methods passes rope_lower=0.0 for exactly this
    reason; the function itself stays fully general.

    Args:
        obs_vals: Bootstrap distribution of the observed (method_a vs
            method_b) statistic.
        null_vals: Bootstrap distribution of the null statistic.
        ci_level: Central probability mass for the CI, e.g. 0.90.
        rope_pct: Central probability mass for the default (computed)
            ROPE, e.g. 95.
        rope_lower: If given, overrides the computed ROPE lower bound.
        rope_upper: If given, overrides the computed ROPE upper bound.

    Returns:
        StatResult with the final (rope, ci, decision) -- decision is
        one of "ACCEPT equivalence (CI entirely inside ROPE)",
        "REJECT equivalence (CI entirely outside ROPE)", or
        "INCONCLUSIVE (CI partially overlaps ROPE)".
    """
    computed_lower, computed_upper = quantile_interval(null_vals, rope_pct / 100)
    final_rope_lower = rope_lower if rope_lower is not None else computed_lower
    final_rope_upper = rope_upper if rope_upper is not None else computed_upper
    ci_lower, ci_upper = quantile_interval(obs_vals, ci_level)

    if ci_lower >= final_rope_lower and ci_upper <= final_rope_upper:
        decision = "ACCEPT equivalence (CI entirely inside ROPE)"
    elif ci_lower > final_rope_upper or ci_upper < final_rope_lower:
        decision = "REJECT equivalence (CI entirely outside ROPE)"
    else:
        decision = "INCONCLUSIVE (CI partially overlaps ROPE)"

    return StatResult(
        rope=(final_rope_lower, final_rope_upper), ci=(ci_lower, ci_upper), decision=decision
    )


# ------------------------------------------------------------------- main --
def compare_methods(
    method_a: FloatArray,
    method_b: FloatArray,
    metrics: list[Metric] | None = None,
    n_boot: int = 1000,
    ci_level: float = 0.90,
    rope_pct: float = 95,
    seed: int = 0,
    rope_lower: float | None = 0.0,
) -> dict[str, StatResult]:
    """Compare method_a and method_b via bootstrap + ROPE/CI, over one
    or more metrics.

    Args:
        method_a: 1D array of already-uncorrelated (iid) posterior
            draws, treated as the reference for the null.
        method_b: 1D array of already-uncorrelated (iid) posterior draws.
        metrics: Metrics to evaluate; defaults to DEFAULT_METRICS
            (Wasserstein only).
        n_boot: Number of bootstrap iterations.
        ci_level: Central probability mass for the CI.
        rope_pct: Central probability mass for the ROPE's computed
            bound(s).
        seed: Seed for the single rng stream used throughout (fully
            reproducible given the same seed and inputs).
        rope_lower: Passed through to rope_ci_decision for every metric.
            Defaults to 0.0, since both bundled metrics (Wasserstein,
            LowerBoundaryConcentrationDifference) are non-negative by
            construction. Set to None if you add a signed metric and
            want the ROPE's lower bound computed from null_vals instead.

    Returns:
        Dict mapping each metric's name to its StatResult.
    """
    if metrics is None:
        metrics = DEFAULT_METRICS

    rng = np.random.default_rng(seed)
    method_a = np.asarray(method_a).ravel()
    method_b = np.asarray(method_b).ravel()

    n_a, n_b = len(method_a), len(method_b)
    print(f"n(method_a)={n_a}, n(method_b)={n_b} "
          f"-> each bootstrapped at its own natural size")
    print(f"metrics: {[m.name for m in metrics]}")

    # observed: method_a vs method_b, each at its own natural size
    obs_vals_by_metric = bootstrap_stats(method_a, method_b, metrics, n_boot, rng)

    # null: method_a vs itself, split into two halves. Target sizes are
    # matched to the OBSERVED comparison's roles (n_a, n_b), not to the
    # halves' own (smaller) pool sizes, so null and observed share the
    # same size structure.
    half = n_a // 2
    x_half, y_half = method_a[:half], method_a[half:]
    null_vals_by_metric = bootstrap_stats(
        x_half, y_half, metrics, n_boot, rng, n_target_x=n_a, n_target_y=n_b
    )

    results: dict[str, StatResult] = {}
    for comparison_metric in obs_vals_by_metric:
        obs_vals = obs_vals_by_metric[comparison_metric]
        null_vals = null_vals_by_metric[comparison_metric]
        res = rope_ci_decision(obs_vals, null_vals, ci_level, rope_pct, rope_lower=rope_lower)
        results[comparison_metric] = res
        print(f"\n[{comparison_metric}]")
        print(f"  ROPE (method_a's self-noise) = "
              f"[{res.rope[0]:.4f}, {res.rope[1]:.4f}]")
        print(f"  CI ({int(ci_level*100)}% of observed) = "
              f"[{res.ci[0]:.4f}, {res.ci[1]:.4f}]")
        print(f"  => {res.decision}")

    return results


def has_converged(
    prev_bounds: dict[str, tuple[float, float, float]],
    curr_bounds: dict[str, tuple[float, float, float]],
    rel_tol: float = 0.02,
    abs_tol: float = 1e-3,
) -> tuple[bool, float]:
    """Compare two successive rounds of (rope_upper, ci_lower, ci_upper)
    bounds, one triple per metric. A bound is stable if its absolute
    change is below abs_tol OR its relative change is below rel_tol --
    the absolute floor prevents bounds near zero (e.g. a CI lower bound
    ~0.01) from being judged "unconverged" by relative change alone,
    when the actual movement is just noise well below any scale that
    matters. Works uniformly for bounds of any sign/magnitude.

    Note: this checks only ONE pair of successive rounds. A single
    stable comparison can still be followed by renewed movement (a
    lucky/unlucky pair of rounds landing close by chance) -- see
    compare_methods_converged, which requires two consecutive stable
    rounds before declaring convergence, specifically to guard against
    that.

    Args:
        prev_bounds: Bounds from the previous n_boot round, per metric.
        curr_bounds: Bounds from the current n_boot round, per metric.
        rel_tol: Relative change threshold below which a bound counts
            as stable.
        abs_tol: Absolute change threshold below which a bound counts
            as stable, regardless of relative change.

    Returns:
        (converged, worst_relative_change_among_unstable_bounds) -- the
        second value is purely diagnostic, for progress printing.
    """
    worst_rel_change = 0.0
    converged = True
    for m in curr_bounds:
        for prev_v, curr_v in zip(prev_bounds[m], curr_bounds[m]):
            abs_change = abs(curr_v - prev_v)
            rel_change = abs_change / max(abs(prev_v), 1e-12)
            stable = abs_change < abs_tol or rel_change < rel_tol
            if not stable:
                converged = False
                worst_rel_change = max(worst_rel_change, rel_change)
    return converged, worst_rel_change


def compare_methods_converged(
    method_a: FloatArray,
    method_b: FloatArray,
    metrics: list[Metric] | None = None,
    ci_level: float = 0.90,
    rope_pct: float = 95,
    seed: int = 0,
    rope_lower: float | None = 0.0,
    n_boot_start: int = 500,
    n_boot_max: int = 200000,
    rel_tol: float = 0.02,
    abs_tol: float = 1e-3,
    required_stable_rounds: int = 2,
) -> dict[str, StatResult]:
    """Doubles n_boot (500, 1000, 2000, ...) until has_converged() is
    True for `required_stable_rounds` CONSECUTIVE doublings, or
    n_boot_max is hit. Requiring multiple consecutive stable rounds
    (rather than a single stable pair) guards against declaring
    convergence on a round that happened to land close to the previous
    one by chance and would still wiggle on the next doubling.

    Args:
        method_a: 1D array of already-uncorrelated (iid) posterior
            draws, treated as the reference for the null.
        method_b: 1D array of already-uncorrelated (iid) posterior draws.
        metrics: Metrics to evaluate; defaults to DEFAULT_METRICS.
        ci_level: Central probability mass for the CI.
        rope_pct: Central probability mass for the ROPE's computed
            bound(s).
        seed: Seed used for every compare_methods() call in the loop.
        rope_lower: Passed through to compare_methods.
        n_boot_start: Starting n_boot.
        n_boot_max: Upper cap on n_boot; loop stops here regardless of
            convergence.
        rel_tol: Passed through to has_converged.
        abs_tol: Passed through to has_converged.
        required_stable_rounds: Number of consecutive doublings that
            must each individually pass has_converged() before the
            loop declares overall convergence.

    Returns:
        The compare_methods() result from the final n_boot reached
        (either the converged round or n_boot_max).
    """
    n_boot = n_boot_start
    prev_bounds: dict[str, tuple[float, float, float]] | None = None
    consecutive_stable = 0

    while True:
        print(f"\n--- n_boot = {n_boot} ---")
        results = compare_methods(method_a, method_b, metrics=metrics, n_boot=n_boot,
                                   ci_level=ci_level, rope_pct=rope_pct, seed=seed,
                                   rope_lower=rope_lower)
        curr_bounds = {m: (r.rope[1], r.ci[0], r.ci[1]) for m, r in results.items()}

        if prev_bounds is not None:
            stable, worst_rel_change = has_converged(
                prev_bounds, curr_bounds, rel_tol=rel_tol, abs_tol=abs_tol
            )
            consecutive_stable = consecutive_stable + 1 if stable else 0
            print(f"  worst remaining relative change (above abs_tol floor): "
                  f"{worst_rel_change:.3f}  "
                  f"(consecutive stable rounds: {consecutive_stable}/{required_stable_rounds})")
            if consecutive_stable >= required_stable_rounds:
                print(f"  Converged ({required_stable_rounds} consecutive stable rounds) "
                      f"at n_boot = {n_boot}")
                return results

        if n_boot >= n_boot_max:
            print(f"  Reached n_boot_max = {n_boot_max} without full convergence; "
                  f"using this result.")
            return results

        prev_bounds = curr_bounds
        n_boot = min(n_boot * 2, n_boot_max)


rng = np.random.default_rng(42)
compare_methods_converged(uncorr_winbugs_sigma_eff.flatten(),
                         uncorr_pymc_sigma_eff.flatten(),
                         metrics=[WassersteinMetric(),
                                    LowerBoundaryConcentrationDifference(integrate_from=0, integrate_to=np.mean([np.median(uncorr_winbugs_sigma_eff.flatten()), np.median(uncorr_pymc_sigma_eff.flatten())]))]
)
compare_methods_converged(uncorr_winbugs_t_eff.flatten(),
                         uncorr_pymc_t_eff.flatten(),
                         metrics=[WassersteinMetric()]
)
```

    
    --- n_boot = 500 ---
    n(method_a)=471, n(method_b)=2668 -> each bootstrapped at its own natural size
    metrics: ['wasserstein', 'lower_boundary_concentration_difference']
    
    [wasserstein]
      ROPE (method_a's self-noise) = [0.0000, 0.0227]
      CI (90% of observed) = [0.0052, 0.0136]
      => ACCEPT equivalence (CI entirely inside ROPE)
    
    [lower_boundary_concentration_difference]
      ROPE (method_a's self-noise) = [0.0000, 0.0777]
      CI (90% of observed) = [0.0145, 0.0603]
      => ACCEPT equivalence (CI entirely inside ROPE)
    
    --- n_boot = 1000 ---
    n(method_a)=471, n(method_b)=2668 -> each bootstrapped at its own natural size
    metrics: ['wasserstein', 'lower_boundary_concentration_difference']
    
    [wasserstein]
      ROPE (method_a's self-noise) = [0.0000, 0.0230]
      CI (90% of observed) = [0.0053, 0.0136]
      => ACCEPT equivalence (CI entirely inside ROPE)
    
    [lower_boundary_concentration_difference]
      ROPE (method_a's self-noise) = [0.0000, 0.0820]
      CI (90% of observed) = [0.0153, 0.0617]
      => ACCEPT equivalence (CI entirely inside ROPE)
      worst remaining relative change (above abs_tol floor): 0.054  (consecutive stable rounds: 0/2)
    
    --- n_boot = 2000 ---
    n(method_a)=471, n(method_b)=2668 -> each bootstrapped at its own natural size
    metrics: ['wasserstein', 'lower_boundary_concentration_difference']
    
    [wasserstein]
      ROPE (method_a's self-noise) = [0.0000, 0.0226]
      CI (90% of observed) = [0.0052, 0.0137]
      => ACCEPT equivalence (CI entirely inside ROPE)
    
    [lower_boundary_concentration_difference]
      ROPE (method_a's self-noise) = [0.0000, 0.0803]
      CI (90% of observed) = [0.0144, 0.0625]
      => ACCEPT equivalence (CI entirely inside ROPE)
      worst remaining relative change (above abs_tol floor): 0.000  (consecutive stable rounds: 1/2)
    
    --- n_boot = 4000 ---
    n(method_a)=471, n(method_b)=2668 -> each bootstrapped at its own natural size
    metrics: ['wasserstein', 'lower_boundary_concentration_difference']
    
    [wasserstein]
      ROPE (method_a's self-noise) = [0.0000, 0.0226]
      CI (90% of observed) = [0.0052, 0.0137]
      => ACCEPT equivalence (CI entirely inside ROPE)
    
    [lower_boundary_concentration_difference]
      ROPE (method_a's self-noise) = [0.0000, 0.0788]
      CI (90% of observed) = [0.0154, 0.0618]
      => ACCEPT equivalence (CI entirely inside ROPE)
      worst remaining relative change (above abs_tol floor): 0.073  (consecutive stable rounds: 0/2)
    
    --- n_boot = 8000 ---
    n(method_a)=471, n(method_b)=2668 -> each bootstrapped at its own natural size
    metrics: ['wasserstein', 'lower_boundary_concentration_difference']
    
    [wasserstein]
      ROPE (method_a's self-noise) = [0.0000, 0.0227]
      CI (90% of observed) = [0.0052, 0.0137]
      => ACCEPT equivalence (CI entirely inside ROPE)
    
    [lower_boundary_concentration_difference]
      ROPE (method_a's self-noise) = [0.0000, 0.0797]
      CI (90% of observed) = [0.0151, 0.0619]
      => ACCEPT equivalence (CI entirely inside ROPE)
      worst remaining relative change (above abs_tol floor): 0.000  (consecutive stable rounds: 1/2)
    
    --- n_boot = 16000 ---
    n(method_a)=471, n(method_b)=2668 -> each bootstrapped at its own natural size
    metrics: ['wasserstein', 'lower_boundary_concentration_difference']
    
    [wasserstein]
      ROPE (method_a's self-noise) = [0.0000, 0.0228]
      CI (90% of observed) = [0.0052, 0.0138]
      => ACCEPT equivalence (CI entirely inside ROPE)
    
    [lower_boundary_concentration_difference]
      ROPE (method_a's self-noise) = [0.0000, 0.0799]
      CI (90% of observed) = [0.0148, 0.0617]
      => ACCEPT equivalence (CI entirely inside ROPE)
      worst remaining relative change (above abs_tol floor): 0.000  (consecutive stable rounds: 2/2)
      Converged (2 consecutive stable rounds) at n_boot = 16000
    
    --- n_boot = 500 ---
    n(method_a)=6000, n(method_b)=4000 -> each bootstrapped at its own natural size
    metrics: ['wasserstein']
    
    [wasserstein]
      ROPE (method_a's self-noise) = [0.0000, 0.0051]
      CI (90% of observed) = [0.0016, 0.0036]
      => ACCEPT equivalence (CI entirely inside ROPE)
    
    --- n_boot = 1000 ---
    n(method_a)=6000, n(method_b)=4000 -> each bootstrapped at its own natural size
    metrics: ['wasserstein']
    
    [wasserstein]
      ROPE (method_a's self-noise) = [0.0000, 0.0051]
      CI (90% of observed) = [0.0016, 0.0036]
      => ACCEPT equivalence (CI entirely inside ROPE)
      worst remaining relative change (above abs_tol floor): 0.000  (consecutive stable rounds: 1/2)
    
    --- n_boot = 2000 ---
    n(method_a)=6000, n(method_b)=4000 -> each bootstrapped at its own natural size
    metrics: ['wasserstein']
    
    [wasserstein]
      ROPE (method_a's self-noise) = [0.0000, 0.0051]
      CI (90% of observed) = [0.0016, 0.0036]
      => ACCEPT equivalence (CI entirely inside ROPE)
      worst remaining relative change (above abs_tol floor): 0.000  (consecutive stable rounds: 2/2)
      Converged (2 consecutive stable rounds) at n_boot = 2000





    {'wasserstein': StatResult(rope=(0.0, 0.005085924279166664), ci=(0.0015627057025660003, 0.0035879381281343522), decision='ACCEPT equivalence (CI entirely inside ROPE)')}



--------

### Appendix

#### 1. Retrieving the standard definition of the logit function

By using the definition of $d_{i}$ and $\delta_{i,1k}$ we can write:

$$
\begin{aligned}
\text{logit}(p_{ik}) &= \text{log}\left(\frac{p_{i1}}{1 - p_{i1}}\right) + \text{log}\left(\frac{p_{ik} \cdot (1 - p_{i1})}{p_{i1} \cdot (1 - p_{ik})}\right) \\
&= \text{log}(p_{i1}) - \text{log}(1 - p_{i1}) + \text{log}(p_{ik}) + \text{log}(1 - p_{i1}) - \text{log}(p_{i1}) - \text{log}(1 - p_{ik}) \\
&= \text{log}\left(\frac{p_{ik}}{1 - p_{ik}}\right)
\end{aligned}
$$

We retrieved the standard definition of the [logit function](https://fr.wikipedia.org/wiki/Logit):

$$
\begin{aligned}
\text{logit}(p_{ik}) = \text{log}(\frac{p_{ik}}{1-p_{ik}})
\end{aligned}
$$

#### 2. Fixing convergence issues

Many aspects of what is discussed in this section is also well described in `Agustina Arroyuelo . "Diagnosing Biased Inference with Divergences". In: PyMC Examples. Ed. by PyMC Team. DOI: 10.5281/zenodo.5654871`

**Reminders**

The posterior distribution, i.e. the distribution of parameters $\boldsymbol{q}$ given the observed data $\mathrm{\mathbf{D}}$, is the distribution we want to estimate and is defined by Bayes theorem:

$$
\begin{aligned}
p(\boldsymbol{q} \mid \mathbf{D})
&= \frac{p(\mathbf{D} \mid \boldsymbol{q}) \, p(\boldsymbol{q})}{p(\mathbf{D})} \\
&= p(\mathbf{D} \mid \boldsymbol{q}) \, p(\boldsymbol{q}) \times \text{const} \\
&\equiv \pi(\boldsymbol{q})
\end{aligned}
$$

where $p(\mathbf{D} \mid \boldsymbol{q})$ is the likelihood function, $p(\mathrm{\boldsymbol{q})}$ the prior distribution of parameters and $p(\mathbf{D})$ the distribution of observed data under our model. For numerical considerations we use log transform instead:

$$
\begin{aligned}
\log \pi(\boldsymbol{q})
&= \log p(\mathbf{D} \mid \boldsymbol{q})
+ \log p(\boldsymbol{q})
+ \text{const}
\end{aligned}
$$

One possible approach to estimate the posterior distribution is through Hamiltonian Monte Carlo (HMC) ([ref](https://arxiv.org/abs/1701.02434)) which is grounded in Hamiltonian mechanics. This is the exact approach we've used here, where we employed a NUTS sampler ([ref](https://www.pymc.io/projects/docs/en/v5.9.1/api/generated/pymc.NUTS.html), [ref](https://www.jmlr.org/papers/volume15/hoffman14a/hoffman14a.pdf)) to sample the posterior distribution. In this approach, one introduces auxiliary momentum parameters $\boldsymbol{p}$ to complement each dimension of our target parameter space (similarly to the physics definition: $\boldsymbol{p} = m \dot{\boldsymbol{q}}$, where $m$ are weights/masses) in order to more efficiently sample the target distribution. We refer to the well written section 3. of [ref](https://arxiv.org/abs/1701.02434) to further understand the role of the auxiliary momentum parameters. The joint probability distribution of $\boldsymbol{p}$ and $\boldsymbol{q}$ of phase space is defined as:

$$
\pi(\boldsymbol{q}, \boldsymbol{p}) = \pi(\boldsymbol{p} \mid \boldsymbol{q}) \, \pi(\boldsymbol{q})
$$


which we can relate to the Hamiltonian function with:

$$
\begin{aligned}
\mathcal{H}(\boldsymbol{q}, \boldsymbol{p})
&\equiv -\log \pi(\boldsymbol{q}, \boldsymbol{p}) \\
&= -\log \pi(\boldsymbol{p} \mid \boldsymbol{q}) - \log \pi(\boldsymbol{q}) \\
&\equiv K(\boldsymbol{p},\boldsymbol{q}) + U(\boldsymbol{q})
\end{aligned}
$$


Some notes for statistical physicists: (i) as opposed to its definition in our field, here the kinetic energy not only depends on the auxiliary momentum parameters $\boldsymbol{p}$ but also on the parameters of interest $\boldsymbol{q}$, indeed in the more general Riemannian HMC (not what's done here), masses vary with the current positions in parameter space to adapt to the curvature at each point in $\boldsymbol{q}$, (ii) in this context of Bayesian parameter estimation, the thermodynamic beta equals one and hence is absent from the definition of $U$.

As in statistical mechanics, one then propagates the dynamics/exploration of parameter space by integrating Newton's equation of motion. In this code we've used the leapfrog integrator which is a discrete integrator and therefore only approximates the gradient of the posterior. Divergences happen when numerical error associated with integrator approximations is too large, and this (per integration step) error is proportional to the square of the integration step size $\epsilon$ and the Hessian with respect to $q$, the latter describing the curvature of the posterior distribution.

For simplicity, we'll describe the Hessian only for the specific term of the posterior that causes divergences in our model, i.e. the relative effect normal prior:


Simplified potential energy:

$$
\begin{aligned}
U(\delta,\sigma) &= -\frac{(\delta - d)^2}{2\sigma^2} - \log \sigma
\end{aligned}
$$

First-order partial derivatives:

$$
\frac{\partial U}{\partial \delta} = -\frac{\delta - d}{\sigma^2}
$$

$$
\frac{\partial U}{\partial \sigma} = \frac{(\delta - d)^2}{\sigma^3} - \frac{1}{\sigma}
$$

Second-order partial derivatives:

$$
\frac{\partial^2 U}{\partial \delta^2} = -\frac{1}{\sigma^2}
$$

$$
\frac{\partial^2 U}{\partial \sigma^2} = -\frac{3(\delta - d)^2}{\sigma^4} + \frac{1}{\sigma^2}
$$

$$
\frac{\partial^2 U}{\partial \delta \, \partial \sigma} = \frac{2(\delta - d)}{\sigma^3}
$$

Full Hessian matrix:

$$
\nabla^2 U(\delta, \sigma) = \begin{pmatrix} -\dfrac{1}{\sigma^2} & \dfrac{2(\delta - d)}{\sigma^3} \\[10pt] \dfrac{2(\delta - d)}{\sigma^3} & -\dfrac{3(\delta-d)^2}{\sigma^4} + \dfrac{1}{\sigma^2} \end{pmatrix}
$$

**Consequently, when $\sigma$ goes to zero the Hessian blows up, together with the integration step error, leading to divergence.**

**1. "d+sigma*z" re-parametrization reduces divergences**

Now let's have a look at what happens when we re-parametrize $\delta$ as $\delta = d + \sigma\,z$ :

Simplified potential energy:

$$
\begin{aligned}
U(z, \sigma) &= -\frac{(z\sigma)^2}{2\sigma^2} - \log \sigma \\
&= -\frac{z^2}{2} - \log \sigma
\end{aligned}
$$

Second-order partial derivatives:

$$
\frac{\partial^2 U}{\partial z^2} = -1
$$

$$
\frac{\partial^2 U}{\partial \sigma^2} = -\frac{1}{\sigma^2}
$$

$$
\frac{\partial^2 U}{\partial z \, \partial \sigma} = 0
$$

The full Hessian becomes:

$$
\nabla^2 U(z, \sigma) = \begin{pmatrix} -1 & 0 \\[6pt] 0 & -\dfrac{1}{\sigma^2} \end{pmatrix}
$$

Where the catastrophic $\sigma^{-4}$ term and the off-diagonal curvature coupling are gone, flattening the curvature of the log-posterior, and improving convergence.

**2. Fix through smaller step-size**

In fact in this case, re-parametrizing $\delta$ decreased the number of divergent events from 136 to 12, but was not sufficient to completely remove divergent behavior of the integrator. We therefore tuned the other parameter controlling the integrator error, which is, as exposed earlier, the integrator step-size. To do that, we've increased the acceptance rate of the NUTS sampler from 90% to 95%, mechanically decreasing the integrator step-size and completely solving divergence of our model.

Bellow cells show that without re-parametrization and smaller step-size, our model diverges:


```python
with pm.Model() as model:
    d = pm.Normal("mean_treatment_effect", mu=0, sigma=100)
    sigma = pm.Uniform("between_trial_variability", lower=0, upper=5)
    mu = pm.Normal("trial_specific_baseline", mu=0, sigma=100, shape=n_trials)
    # 1. Problematic posterior geometry and ...
    delta = pm.Normal("delta", mu=d, sigma=sigma, shape=n_trials)
    p_control = pm.Deterministic(name='p_control', var=pm.math.invlogit(mu))
    p_treatment = pm.Deterministic(name='p_treatment', var=pm.math.invlogit(mu + delta))
    r_control_obs = pm.Binomial("r_control", 
                                 n=data['n_control'].values,
                                 p=p_control,
                                 observed=data['r_control'].values)
    r_treatment_obs = pm.Binomial("r_treatment",
                                   n=data['n_treatment'].values,
                                   p=p_treatment,
                                   observed=data['r_treatment'].values)
    # 2. ... step-size is too large (controlled through acceptance rate "target_accept", which is set to 90% by default)
    divergent_trace = pm.sample(2000, tune=1000, random_seed=42, return_inferencedata=True, quiet=False)
    
    ppc = pm.sample_posterior_predictive(
        trace,
        random_seed=42
    )

validate_posterior_sampling(divergent_trace)
```

    Initializing NUTS using jitter+adapt_diag...
    Multiprocess sampling (4 chains in 4 jobs)
    NUTS: [mean_treatment_effect, between_trial_variability, trial_specific_baseline, delta]



    Output()



<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"></pre>



    Sampling 4 chains for 1_000 tune and 2_000 draw iterations (4_000 + 8_000 draws total) took 6 seconds.
    There were 136 divergences after tuning. Increase `target_accept` or reparameterize.
    The rhat statistic is larger than 1.01 for some parameters. This indicates problems during sampling. See https://arxiv.org/abs/1903.08008 for details
    The effective sample size per chain is smaller than 100 for some parameters.  A higher number is needed for reliable rhat and ess computation. See https://arxiv.org/abs/1903.08008 for details
    Sampling: [delta, r_control, r_treatment]



    Output()



<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"></pre>




    ---------------------------------------------------------------------------

    RuntimeError                              Traceback (most recent call last)

    Cell In[57], line 25
         21         trace,
         22         random_seed=42
         23     )
         24 
    ---> 25 validate_posterior_sampling(divergent_trace)


    Cell In[5], line 5, in validate_posterior_sampling(trace)
          1 def validate_posterior_sampling(trace: az.InferenceData) -> None:
          2     """Make typical diagnostics to check Bayesian Monte Carlo models"""
          3     divergence_number =trace.sample_stats.diverging.sum().item()
          4     if  divergence_number != 0:
    ----> 5         raise RuntimeError(f"Divergences found in the trace, number of divergences: {divergence_number}")
          6     # Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. & Bürkner, P.-C. Rank-Normalization, Folding, and Localization: An Improved Rˆ for Assessing Convergence of MCMC (with Discussion). Bayesian Anal. 16, (2021).
          7     if not (az.rhat(trace) < 1.01).all():
          8         raise RuntimeError("Chains did not converge (r_hat >= 1.01)")


    RuntimeError: Divergences found in the trace, number of divergences: 136



```python
# Left column: marginal posterior distribution for each parameter for each chain, right column: time series for each parameter for each chain.
# Both plot types allow to check for stationary sampling and mixing between chains.
az.plot_trace(divergent_trace)

# Plot joint posterior distributions of pairs of parameters. Here we only plot the problematic pairs that create funnel-shape joint posterior.
# Any divergence would be plotted as orange dots. If divergences are locallized this suggests problematic geometry whereas dispersed suggests tuning issues (e.g. integrator step size)
# Limitations: lot of pairs when many parameters, funnel of dimension > 2 not visible
fig, axes = plt.subplots(4, 6, figsize=(20, 12))
for i, ax in zip(range(22), axes.flat):
    az.plot_pair(divergent_trace, var_names=['delta', 'between_trial_variability'],
                 coords={'delta_dim_0': [i]}, divergences=True, ax=ax)
plt.tight_layout()

```


    
![png](beta_blockers_files/beta_blockers_28_0.png)
    



    
![png](beta_blockers_files/beta_blockers_28_1.png)
    



```python
with pm.Model() as model:
    d = pm.Normal("mean_treatment_effect", mu=0, sigma=100)
    sigma = pm.Uniform("between_trial_variability", lower=0, upper=5)
    z = pm.Normal("z", 0, 1, shape=n_trials)
    mu = pm.Normal("trial_specific_baseline", mu=0, sigma=100, shape=n_trials)
    # 1. Posterior geometry is fixed bellow ...
    delta = pm.Deterministic("relative_effect", d + sigma * z)
    p_control = pm.Deterministic(name='p_control', var=pm.math.invlogit(mu))
    p_treatment = pm.Deterministic(name='p_treatment', var=pm.math.invlogit(mu + delta))
    r_control_obs = pm.Binomial("r_control", 
                                 n=data['n_control'].values,
                                 p=p_control,
                                 observed=data['r_control'].values)
    r_treatment_obs = pm.Binomial("r_treatment",
                                   n=data['n_treatment'].values,
                                   p=p_treatment,
                                   observed=data['r_treatment'].values)
    # 2. ... but step-size is too large (controlled through acceptance rate "target_accept", which is set to 90% by default)
    # Dispersed (vs localized) divergences can be seen in plot_pair() in next cell
    divergent_trace = pm.sample(2000, tune=1000, random_seed=42, return_inferencedata=True, quiet=True)
    
    ppc = pm.sample_posterior_predictive(
        trace,
        random_seed=42
    )

validate_posterior_sampling(divergent_trace)
```

    Sampling: [r_control, r_treatment]



    Output()



<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"></pre>




    ---------------------------------------------------------------------------

    RuntimeError                              Traceback (most recent call last)

    Cell In[10], line 26
         22         trace,
         23         random_seed=42
         24     )
         25 
    ---> 26 validate_posterior_sampling(divergent_trace)


    Cell In[4], line 4, in validate_posterior_sampling(trace)
          1 def validate_posterior_sampling(trace: az.InferenceData) -> None:
          2     divergence_number =trace.sample_stats.diverging.sum().item()
          3     if  divergence_number != 0:
    ----> 4         raise RuntimeError(f"Divergences found in the trace, number of divergences: {divergence_number}")
          5     # Vehtari, A., Gelman, A., Simpson, D., Carpenter, B. & Bürkner, P.-C. Rank-Normalization, Folding, and Localization: An Improved Rˆ for Assessing Convergence of MCMC (with Discussion). Bayesian Anal. 16, (2021).
          6     if not (az.rhat(trace) < 1.01).all():
          7         raise RuntimeError("Chains did not converge (r_hat >= 1.01)")


    RuntimeError: Divergences found in the trace, number of divergences: 12



```python
# Left column: marginal posterior distribution for each parameter for each chain, right column: time series for each parameter for each chain.
# Both plot types allow to check for stationary sampling and mixing between chains.
az.plot_trace(divergent_trace)

# Plot joint posterior distributions of pairs of parameters. Here we only plot the problematic pairs that create funnel-shape joint posterior.
# Any divergence would be plotted as orange dots. If divergences are locallized this suggests problematic geometry whereas dispersed suggests tuning issues (e.g. integrator step size)
# Limitations: lot of pairs when many parameters, funnel of dimension > 2 not visible
fig, axes = plt.subplots(4, 6, figsize=(20, 12))
for i, ax in zip(range(22), axes.flat):
    az.plot_pair(divergent_trace, var_names=['relative_effect', 'between_trial_variability'],
                 coords={'relative_effect_dim_0': [i]}, divergences=True, ax=ax)
plt.tight_layout()
```


    
![png](beta_blockers_files/beta_blockers_30_0.png)
    



    
![png](beta_blockers_files/beta_blockers_30_1.png)
    

