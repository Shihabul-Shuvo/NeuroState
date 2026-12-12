import os
import argparse
import datetime
import time
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parent
for _key, _sub in (('TORCH_HOME', 'torch'), ('XDG_CACHE_HOME', 'xdg'), ('MPLCONFIGDIR', 'mpl'), ('NILEARN_DATA', 'nilearn'),
                   ('MNE_DATA', 'mne'), ('MNE_HOME', 'mne')):
    os.environ.setdefault(_key, str(CODE_ROOT / '.cache' / _sub))

import torch

from util import *


STAGES = {'sim': ['simulate', 'fit', 'calibrate', 'score', 'identifiability', 'evaluate', 'report'],
          'real': ['preprocess', 'fit', 'calibrate', 'score', 'evaluate', 'report']}


def get_args_parser():
    parser = argparse.ArgumentParser(
        'NeuroState: robust attribution of neural context transitions under delayed and unreliable EEG-fMRI observations', add_help=False)
    parser.add_argument('--experiment', default='sim', choices=list(STAGES), help='known-cause simulations or held-out EEG-fMRI (ds007216)')
    parser.add_argument('--stage', default='all', choices=['all'] + sorted(set(sum(STAGES.values(), []))),
                        help='pipeline stage to run (default: all stages of the experiment, in order)')
    parser.add_argument('--data-path', default=str(CODE_ROOT / 'data' / 'ds007216'), type=str, help='BIDS root of OpenNeuro ds007216 v1.2.0')
    parser.add_argument('--output_dir', default='', type=str, help='path for all outputs (default: results/<experiment>)')
    parser.add_argument('--cache-dir', default=str(CODE_ROOT / '.cache'), type=str, help='atlas and template cache')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--threads', default=0, type=int, help='torch CPU threads; 0 keeps the default')
    parser.add_argument('--overwrite', action='store_true', help='recompute cached outputs of the selected stages')

    parser.add_argument('--latent-dim', default=16, type=int, help='latent dimension d on real data')
    parser.add_argument('--sim-latent-dim', default=8, type=int, help='latent dimension d of the simulator and its fitted model')
    parser.add_argument('--regimes', default=3, type=int, help='number of regimes K')
    parser.add_argument('--lags', default=20, type=int, help='lag window L of the lag-augmented state (s)')
    parser.add_argument('--history', default=60, type=int, help='|F0| (s)')
    parser.add_argument('--attribution', default=16, type=int, help='|A| (s)')
    parser.add_argument('--horizon', default=20, type=int, help='|V| (s)')
    parser.add_argument('--fit-steps', default=[300, 300, 200], type=int, nargs=3, help='optimizer steps of the three fitting stages')
    parser.add_argument('--fit-batch', default=16, type=int, help='training chunks per step')
    parser.add_argument('--lr', default=0.01, type=float)
    parser.add_argument('--chunk-len', default=64, type=int, help='training chunk length (s)')
    parser.add_argument('--log-every', default=25, type=int)
    parser.add_argument('--trans-concentration', default=1.0, type=float, help='Dirichlet concentration of the transition prior')
    parser.add_argument('--sticky', default=50.0, type=float, help='extra self-transition concentration of the sticky prior')
    parser.add_argument('--hrf-prior-sd', default=[1.0, 0.2], type=float, nargs=2, help='participant latency (s) and log-dispersion prior SDs')
    parser.add_argument('--amp-prior-sd', default=0.2, type=float, help='participant log-amplitude prior SD')
    parser.add_argument('--baseline-prior-sd', default=0.5, type=float, help='participant BOLD baseline prior SD (%% signal)')
    parser.add_argument('--nuisance-l1', default=0.01, type=float, help='sparsity weight on nuisance loadings G_E and D_B')

    parser.add_argument('--switch-offsets', default=[0, 2, 4], type=int, nargs='+', help='H_N switch onsets within A (s)')
    parser.add_argument('--hrf-latency-dev', default=[-1.5, 0.0, 1.5], type=float, nargs='+', help='H_D latency changes (s)')
    parser.add_argument('--hrf-dispersion-dev', default=[0.8, 1.0, 1.25], type=float, nargs='+', help='H_D dispersion factors')
    parser.add_argument('--hrf-ramp', default=4.0, type=float, help='ramp of hemodynamic changes (s)')
    parser.add_argument('--eeg-anomaly-onsets', default=[0, 4, 8, 12], type=int, nargs='+', help='H_A EEG anomaly onsets within A (s)')
    parser.add_argument('--eeg-anomaly-len', default=4, type=int, help='H_A EEG anomaly duration (s)')
    parser.add_argument('--bold-anomaly-onsets', default=[0, 2, 4, 6], type=int, nargs='+', help='H_A BOLD anomaly first volume within A')
    parser.add_argument('--bold-anomaly-vols', default=2, type=int, help='H_A BOLD anomaly duration (volumes)')
    parser.add_argument('--anomaly-scale', default=9.0, type=float, help='variance scale of sparse anomaly blocks')

    parser.add_argument('--nuisance-latency', default=[-1.0, 0.0, 1.0], type=float, nargs='+', help='latency offsets in U (s)')
    parser.add_argument('--nuisance-eeg-scale', default=[0.8, 1.0, 1.25], type=float, nargs='+', help='EEG noise scales in U')
    parser.add_argument('--nuisance-bold-scale', default=[0.8, 1.0, 1.25], type=float, nargs='+', help='BOLD noise scales in U')

    parser.add_argument('--prior', default=[0.40, 0.18, 0.18, 0.18, 0.06], type=float, nargs=5, help='pi for (H0, HN, HD, HA, HM)')
    parser.add_argument('--tau', default=2.0, type=float, help='plausibility margin (nats)')
    parser.add_argument('--gamma', default=2.5, type=float, help='fit-screen threshold')
    parser.add_argument('--kappa', default=1.6, type=float, help='covariance inflation of the rejection forecast')
    parser.add_argument('--Tc', default=1.0, type=float, help='weight temperature')
    parser.add_argument('--m0', default=5.0, type=float, help='non-inferiority margin (nats per event)')
    parser.add_argument('--prune', default=1e-3, type=float, help='posterior mass below which forecast components are dropped')
    parser.add_argument('--batch', default=1024, type=int, help='filters per batched Kalman pass')

    parser.add_argument('--coverage', default=0.8, type=float, help='coverage of the selective risk')
    parser.add_argument('--ece-bins', default=10, type=int)
    parser.add_argument('--near-threshold', default=0.35, type=float, help='e* above which an event is near-equivalent')
    parser.add_argument('--estar-draws', default=16, type=int, help='Monte Carlo draws per event for e*')
    parser.add_argument('--unique-threshold', default=0.9, type=float, help='top weight counted as a unique verdict for comparators')
    parser.add_argument('--n-boot', default=10000, type=int, help='participant-level bootstrap resamples')
    parser.add_argument('--ci', default=95.0, type=float)
    parser.add_argument('--coverage-levels', default=[0.5, 0.6, 0.7, 0.8, 0.9, 0.95], type=float, nargs='+', help='central interval levels')

    parser.add_argument('--sim-participants-per-split', default=20, type=int)
    parser.add_argument('--sim-parcels', default=100, type=int)
    parser.add_argument('--sim-runs', default=2, type=int, help='training runs per simulated participant')
    parser.add_argument('--sim-run-len', default=600, type=int, help='simulated training run length (s)')
    parser.add_argument('--sim-val-events', default=1500, type=int)
    parser.add_argument('--sim-test-events', default=7500, type=int)
    parser.add_argument('--sim-test-delta', default=1.0, type=float, help='misspecification of the held-out test generators')
    parser.add_argument('--sim-deltas', default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5], type=float, nargs='+', help='misspecification sweep')
    parser.add_argument('--sim-sweep-events', default=2000, type=int, help='test events per sweep level')
    parser.add_argument('--sim-eeg-snr', default=-2.0, type=float, help='EEG signal-to-noise ratio (dB)')
    parser.add_argument('--sim-bold-snr', default=0.0, type=float, help='BOLD signal-to-noise ratio (dB)')
    parser.add_argument('--sim-latency-sd', default=0.75, type=float, help='participant hemodynamic latency SD (s)')
    parser.add_argument('--sim-clock-rate', default=0.1, type=float, help='share of events with an acquisition-clock error')
    parser.add_argument('--id-eeg-snr', default=[-12.0, -9.0, -6.0, -3.0, 0.0, 3.0, 6.0], type=float, nargs='+', help='e* grid: EEG SNR (dB)')
    parser.add_argument('--id-latency-sd', default=[0.25, 0.5, 0.75, 1.0, 1.5, 2.0], type=float, nargs='+', help='e* grid: latency SD (s)')
    parser.add_argument('--id-draws', default=24, type=int, help='H_N and H_D events per e* grid cell')
    parser.add_argument('--gh-nodes', default=5, type=int, help='Gauss-Hermite nodes over latency for the true-model scores')

    parser.add_argument('--folds', default=6, type=int, help='participant groups (outer folds)')
    parser.add_argument('--seeds', default=3, type=int, help='seeds per fold')
    parser.add_argument('--eeg-components', default=24, type=int, help='principal components of the EEG band-power features')
    parser.add_argument('--detector-rate', default=24.0, type=float, help='transition proposals per hour')
    parser.add_argument('--injections-per-run', default=4, type=int, help='injections per held-out run and type')
    parser.add_argument('--tr', default=2.0, type=float, help='BOLD repetition time (s)')
    parser.add_argument('--fd-threshold', default=0.5, type=float, help='framewise displacement threshold (mm)')
    parser.add_argument('--fd-max-fraction', default=0.2, type=float, help='maximum share of volumes above the FD threshold')
    parser.add_argument('--causality-checks', default=64, type=int, help='truncated reruns of the causal pipeline')
    parser.add_argument('--offline', action='store_true', help='zero-phase filtering and full-run templates (sensitivity analysis)')
    parser.add_argument('--offline-results', default='', type=str, help='results.json of the offline-pipeline run to compare against')
    return parser


def main(args):
    print(args)
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    ws = Workspace(args.output_dir)
    runners = {'simulate': stage_simulate, 'preprocess': stage_preprocess, 'fit': stage_fit, 'calibrate': stage_calibrate, 'score': stage_score,
               'identifiability': stage_identifiability, 'evaluate': stage_evaluate, 'report': stage_report}
    stages = STAGES[args.experiment] if args.stage == 'all' else [args.stage]
    start_time = time.time()
    for stage in stages:
        stage_start = time.time()
        utils.log(f'stage {stage}: start')
        runners[stage](args, ws)
        utils.log(f'stage {stage}: done in {datetime.timedelta(seconds=int(time.time() - stage_start))}')
    print('Total time {}'.format(str(datetime.timedelta(seconds=int(time.time() - start_time)))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        'NeuroState: robust attribution of neural context transitions under delayed and unreliable EEG-fMRI observations', parents=[get_args_parser()])
    args = parser.parse_args()
    args.output_dir = args.output_dir or str(CODE_ROOT / 'results' / args.experiment)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
