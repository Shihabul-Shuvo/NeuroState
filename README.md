<div align="center">

<h1>NeuroState<br>Robust Attribution of Neural Context Transitions under Delayed and Unreliable EEG&ndash;fMRI Observations</h1>

**Md Shihabul Islam Shovo**<sup>1</sup> &nbsp;·&nbsp; **Nishi Kanta Paul**<sup>1</sup>

<sup>1</sup>NIMISHES Lab, Dhaka, Bangladesh

*AAAIW 2027 · 2nd International Workshop on Neuro for AI & AI for Neuro: Towards Multi-Modal Natural Intelligence*

![AAAIW 2027](https://img.shields.io/badge/AAAIW-2027-1f6feb.svg)
![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg?logo=python&logoColor=white)
![PyTorch 2.8](https://img.shields.io/badge/PyTorch-2.8-EE4C2C.svg?logo=pytorch&logoColor=white)

</div>

<p align="center">
  <img src="assets/architecture.png" width="95%" alt="Switching generative model, local hypotheses and robust rule">
</p>

<p align="center"><em>
EEG (1&nbsp;s) and BOLD (2&nbsp;s) are read out from a shared switching latent state, instantaneously and through a
delayed hemodynamic response. Five local hypotheses are scored on window <strong>A</strong> over the nuisance set;
the robust rule returns a verdict and weights that forecast the held-out window <strong>V</strong>.
</em></p>

## Overview

An apparent transition in simultaneous EEG&ndash;fMRI need not reflect a change in neural dynamics: altered hemodynamic
timing, transient artifacts and acquisition errors can produce similar signatures. NeuroState couples a switching
latent dynamical model with EEG and BOLD observation models and compares five local hypotheses at each candidate
event: no change ($H_0$), neural regime switch ($H_N$), hemodynamic timing change ($H_D$), transient artifact ($H_A$)
and mixed change ($H_M$). Hypotheses are scored on a post-event attribution window $A$ over a prespecified nuisance set
$\mathcal{U}$ of plausible observation models. A robust rule returns a unique explanation, a plausible set or a
rejection, and its weights forecast a later, disjoint window $V$.

## Method

**Generative model.** On a 1&nbsp;s grid, $z_{t+1}=A_{c_t}z_t+B_{c_t}u_t+\epsilon_t$ with a sticky, covariate-informed
regime chain $c_t$. EEG band-power features are an instantaneous read-out $W_Ez_t+G_Ea^E_t$ with quality-conditioned
noise $\Sigma_E(q^E_t)$. BOLD is measured at the actual acquisition times through a double-gamma response
$h(\ell;\phi)=\beta\,g(\ell-\lambda;\theta)$,
$\mu^B_{n,p}=b_{s,p}+\sum_{\ell=0}^{L}h(\ell;\phi_{s,p})[W_Bz]_{t^B_n-\ell}+D_{B,p}a^B_n$, with participant-level
parameters shrunk toward a population reference. With the state augmented by $L$ lags the model is linear-Gaussian
given the regime path, so every score is an exact Kalman-filter log predictive density.

**Local hypotheses.** All hypotheses share the fitted model and differ by one prespecified local change $\vartheta$:

| Hypothesis | Local change grid $\Theta_H$ |
|:---|:---|
| $H_0$ no change | none |
| $H_N$ regime switch | switch at $t_0+\{0,2,4\}$&nbsp;s to each other regime |
| $H_D$ hemodynamic change | latency $\{-1.5,0,1.5\}$&nbsp;s &times; dispersion $\{0.8,1,1.25\}$ (null excluded), ramped in over 4&nbsp;s |
| $H_A$ transient artifact | 4&nbsp;s EEG anomaly in one of three regional channel blocks, or a 2-volume global BOLD anomaly |
| $H_M$ mixed change | pairs of central $H_N$, $H_D$ and $H_A$ changes |

$S^A_H(\eta)=\log\sum_{\vartheta}\pi(\vartheta\mid H)\,p(Y_A\mid\mathcal{F}_0,\vartheta,\eta)$ for each of the 27
nuisance settings $\eta$ (latency offset $\{-1,0,1\}$&nbsp;s &times; EEG and BOLD noise scale $\{0.8,1,1.25\}$).

**Robust rule.** A hypothesis is admissible if $\max_\eta\zeta_H(\eta)\ge-\gamma$; the plausible set keeps admissible
hypotheses that no admissible rival dominates by more than $\tau$ for every $\eta$
($M(H,H')=\min_\eta[S_H(\eta)-S_{H'}(\eta)]$). Members are weighted by
$w_H\propto\pi_H\exp(\min_\eta S_H(\eta)/T_c)$, and the forecast is
$\sum_{H\in\mathcal{P}}w_H\sum_\eta\rho_\eta\,p_H(Y_V\mid\eta)$. If no hypothesis is admissible, the event is
rejected and the no-attribution forecast is inflated by $\kappa$.

## Repository structure

```
.
├── main.py                 entry point; runs the pipeline stage by stage
├── models/
│   ├── kalman.py           lag-augmented Kalman filter (ring-buffer lags, exact observation compression), GPB1, sampling
│   └── neurostate.py       switching LDS with EEG/BOLD observation models and three-stage fitting
├── util/
│   ├── hypotheses.py       local change grids, nuisance set, attribution and forecast scores, e* estimation
│   ├── rule.py             robust rule, Bayesian comparators, stacking, ablation variants, log scores
│   ├── simulate.py         known-cause simulator (switching LDS, double-gamma / Balloon hemodynamics, artifacts)
│   ├── datasets.py         causal EEG and BOLD preprocessing of OpenNeuro ds007216
│   ├── injections.py       controlled nuisance injections into held-out runs
│   ├── metrics.py          F1, FN, Rec_N, OC, selective risk, ECE, interval coverage
│   ├── bootstrap.py        participant-level bootstrap and Holm correction
│   ├── engine.py           pipeline stages with caching and resume
│   ├── evaluate.py         all reported quantities with confidence intervals
│   ├── report.py           figures and LaTeX / Markdown / CSV tables
│   └── utils.py
├── scripts/
│   ├── env.sh              keeps the environment and caches inside the repository
│   └── run_full.sh         full experiment (simulation, offline sensitivity run, held-out EEG-fMRI)
├── assets/
└── requirements.txt
```

## Installation

The code was developed with Python 3.11 and PyTorch 2.8 (CPU). From the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The MNI152 template and the Schaefer-100 atlas are fetched by nilearn on first use and cached in `.cache/`.

## Reproducing the paper

The real-data experiment uses [OpenNeuro ds007216](https://openneuro.org/datasets/ds007216) version 1.2.0
(CC0). Download it in BIDS layout, then run everything in order:

```bash
DS007216_PATH=/path/to/ds007216 bash scripts/run_full.sh
```

Or run the stages one at a time. Each stage caches its outputs and resumes after an interruption; add `--overwrite`
to recompute.

```bash
python main.py --experiment sim
python main.py --experiment real --data-path /path/to/ds007216 --stage preprocess
python main.py --experiment real --stage fit
python main.py --experiment real --stage calibrate
python main.py --experiment real --stage score
python main.py --experiment real --stage evaluate
python main.py --experiment real --stage report
```

| Stage | Description |
|:---|:---|
| `simulate` | Simulated participants, true generator, training runs, validation, test, misspecification sweep and identifiability sets |
| `preprocess` | Run discovery and exclusion, causal EEG and BOLD pipelines, causality check on truncated reruns |
| `fit` | Three-stage fit per unit (simulation, or each fold and seed on real data) |
| `calibrate` | Fit-screen normalizers, stacking weights and, on real data, the detector threshold from validation participants |
| `score` | Attribution scores, forecasts, $e^*$ (simulation), predictive marginals and injections (real data) |
| `identifiability` | True-generator and NeuroState scores on the $e^*$ grid of EEG SNR &times; latency variability |
| `evaluate` | All estimands with participant-level bootstrap intervals; `metrics/results.json` and `metrics/summary.csv` |
| `report` | Figures (`fig_sim_results`, `fig_sim_verdicts`, `fig_real_outputs`) and tables (`tab_attribution`, `tab_forecast`, `tab_injection`, `tab_ablation`) |

### Default configuration

The defaults in `main.py` follow the paper.

| Setting | Flag | Default |
|:---|:---|:---|
| Latent dimension $d$ (real / simulation) | `--latent-dim`, `--sim-latent-dim` | 16, 8 |
| Regimes $K$ | `--regimes` | 3 |
| Windows $\lvert\mathcal{F}_0\rvert$, $\lvert A\rvert$, $\lvert V\rvert$ (s) | `--history`, `--attribution`, `--horizon` | 60, 16, 20 |
| Detector rate (per hour) | `--detector-rate` | 24 |
| Nuisance set $\mathcal{U}$ | `--nuisance-latency`, `--nuisance-eeg-scale`, `--nuisance-bold-scale` | {-1,0,1} &times; {0.8,1,1.25} &times; {0.8,1,1.25} |
| Hypothesis prior $\pi$ | `--prior` | 0.40 0.18 0.18 0.18 0.06 |
| $\tau$, $\gamma$, $\kappa$, $T_c$ | `--tau`, `--gamma`, `--kappa`, `--Tc` | 2, 2.5, 1.6, 1 |
| Non-inferiority margin $m_0$ (nats/event) | `--m0` | 5 |
| Near-equivalence threshold on $e^*$ | `--near-threshold` | 0.35 |
| Selective-risk coverage | `--coverage` | 0.8 |
| Outer folds &times; seeds | `--folds`, `--seeds` | 6 &times; 3 |
| Simulated participants per split, parcels | `--sim-participants-per-split`, `--sim-parcels` | 20, 100 |
| Simulated test events, sweep events per level | `--sim-test-events`, `--sim-sweep-events` | 7500, 2000 |
| Misspecification levels $\delta$ | `--sim-deltas` | 0 to 1.5 in steps of 0.25 |
| Bootstrap resamples | `--n-boot` | 10000 |

Run `python main.py --help` for the full list.

## Implementation notes

These are choices the paper leaves open, fixed here before running the experiments.

- **Hemodynamic parameters.** Latency and dispersion are participant-level and shared across parcels, while amplitude
  and baseline are participant- and parcel-level, all shrunk toward population values. Held-out participants use
  the population values. Sharing the response shape across parcels makes the BOLD observation matrix factor
  as $\mathrm{diag}(\beta)W_B(h^\top\otimes I_d)$, so each EEG sample and BOLD volume is compressed exactly to a
  $d$-dimensional observation of the latent state before the Kalman update.
- **Inference.** The $L=20$ lags are stored in a ring buffer, so prediction updates one block row of the covariance.
  History filtering runs in float64. The $27\times|\Theta|$ attribution filters and the forecast filters run batched
  in float32, deduplicated over settings that give identical filters.
- **Fitting.** Each of the three stages maximizes the Kalman likelihood of 64&nbsp;s training chunks, with the regime path
  drawn by GPB1 filtering and backward sampling, plus the sticky Dirichlet prior, the hemodynamic, amplitude and
  baseline shrinkage priors, and an $\ell_1$ penalty on the nuisance loadings.
- **Comparators.** The SLDS posterior is the GPB1 switch probability at $t_1$. The system/observer adaptation compares
  $H_0$, $H_N$ and a pooled observation explanation ($H_D\cup H_A\cup H_M$) at the nominal setting. Stacking weights
  maximize the pooled validation log score (EM over the five nuisance-averaged forecasts); with five weights and
  hundreds of validation events this is used in place of the leave-one-event-out objective.
- **Simulation.** Test generators replace the double-gamma response by a Balloon&ndash;Windkessel model and use
  narrowband EEG artifacts. The sweep mixes the two families by $\delta$, scales noise variance by
  $1+0.6\delta$ and narrows the artifact spectrum. $e^*$ is estimated by Monte Carlo under the true generator.
- **Preprocessing.** Gradient artifacts are removed with averages of the 20 preceding TR epochs and
  ballistocardiogram artifacts with the 30 preceding beats (forward refractory beat detection). Filters are causal
  Butterworth filters. Features are robustly normalized on the 60&nbsp;s run prefix. BOLD volumes are rigidly realigned
  to volume 0, which is registered to MNI152 for Schaefer-100 parcels. BOLD then goes through a causal 0.01&nbsp;Hz
  high-pass and an expanding-window motion regression. The causality check reruns every time-dependent stage on raw
  data truncated at random forecast origins.

## Intended use

This repository is for methods research on EEG&ndash;fMRI modeling. Its verdicts are statements about predictive support
under an explicit observation model, not about neurophysiological causes, and it is not intended for clinical use.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{shovo2027neurostate,
  title     = {NeuroState: Robust Attribution of Neural Context Transitions under Delayed and Unreliable EEG--fMRI Observations},
  author    = {Shovo, Md Shihabul Islam and Paul, Nishi Kanta},
  booktitle = {2nd International Workshop on Neuro for AI \& AI for Neuro: Towards Multi-Modal Natural Intelligence},
  year      = {2027}
}
```

## Acknowledgements

We thank the authors of OpenNeuro ds007216 for making their data available, and the developers of
[PyTorch](https://pytorch.org), [MNE-Python](https://mne.tools), [NiBabel](https://nipy.org/nibabel),
[Nilearn](https://nilearn.github.io) and [DIPY](https://dipy.org). The dataset and atlases remain subject to their own
licenses.

## Contact

For questions, please open an issue or contact Md Shihabul Islam Shovo (shihabul900@gmail.com) or
Nishi Kanta Paul (nishikantapaul108@gmail.com).
