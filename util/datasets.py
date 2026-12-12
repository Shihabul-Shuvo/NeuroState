import os
import glob
import json

import numpy as np
import pandas as pd
from scipy import signal

from .utils import log, ensure_dir, save_json


TRIGGER = 'Tr/T  1'
CHANNELS = ('Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'T7', 'T8', 'P7', 'P8', 'Fz', 'Cz', 'Pz', 'Oz',
            'FC1', 'FC2', 'CP1', 'CP2', 'FC5', 'FC6', 'CP5', 'CP6', 'TP9', 'TP10', 'POz')
REGIONS = (('Fp1', 'Fp2', 'F3', 'F4', 'F7', 'F8', 'Fz', 'FC1', 'FC2', 'FC5', 'FC6'),
           ('C3', 'C4', 'Cz', 'T7', 'T8', 'CP1', 'CP2', 'CP5', 'CP6', 'TP9', 'TP10'),
           ('P3', 'P4', 'P7', 'P8', 'Pz', 'O1', 'O2', 'Oz', 'POz'))
CWL = ('CWL1', 'CWL2', 'CWL3', 'CWL4')
BANDS = ((1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0))
FS = 250
AAS_EPOCHS = 20
BCG_BEATS = 30
BCG_WINDOW = 0.7
BAD_CHANNEL_Z = 5.0
DROPOUT_UV = (0.1, 1000.0)
MARKER_EXCESS = (-1, 0, 1, 2)


def eeg_masks():
    return np.stack([np.repeat(np.isin(CHANNELS, region), len(BANDS)).astype(float) for region in REGIONS])


def find_runs(root):
    entries = []
    for vhdr in sorted(glob.glob(os.path.join(root, 'sub-*', 'ses-*', 'eeg', 'sub-*_eeg.vhdr'))):
        name = os.path.basename(vhdr)[:-len('_eeg.vhdr')]
        func = os.path.join(os.path.dirname(os.path.dirname(vhdr)), 'func', name)
        entries.append({'name': name, 'sub': name.split('_')[0], 'task': name.split('task-')[1].split('_')[0], 'vhdr': vhdr,
                        'eeg_events': vhdr.replace('_eeg.vhdr', '_events.tsv'), 'bold': func + '_bold.nii.gz',
                        'bold_json': func + '_bold.json', 'func_events': func + '_events.tsv'})
    return entries


def volume_times(markers, n_vol, tr):
    excess = len(markers) - n_vol
    if len(markers) == 0 or excess not in MARKER_EXCESS:
        return None
    return markers[:n_vol] if excess >= 0 else np.append(markers, markers[-1] + tr)


def templates(E, n, offline):
    cs = np.vstack([np.zeros((1, E.shape[1])), np.cumsum(E, 0)])
    k = np.arange(len(E))
    if offline:
        lo, hi = np.maximum(k - n // 2, 0), np.minimum(k + n // 2 + 1, len(E))
        count = (hi - lo - 1)[:, None]
        return np.divide(cs[hi] - cs[lo] - E, count, out=np.zeros_like(E), where=count > 0)
    lo = np.maximum(k - n, 0)
    count = (k - lo)[:, None]
    return np.divide(cs[k] - cs[lo], count, out=np.zeros_like(E), where=count > 0)


def subtract(x, starts, length, n, offline):
    starts = starts[(starts >= 0) & (starts < len(x))]
    if len(starts) == 0:
        return x
    out = np.concatenate([x, np.zeros(max(0, int(starts.max()) + length - len(x)))])
    idx = starts[:, None] + np.arange(length)[None]
    out[idx] -= templates(out[idx], n, offline)
    return out[:len(x)]


def beats(ecg, height):
    keep = []
    for p in signal.find_peaks(np.abs(ecg), height=height)[0]:
        if not keep or p - keep[-1] >= int(0.4 * FS):
            keep.append(p)
    return np.array(keep, dtype=int)


def band_power(x, start, T, bands):
    seg = x[start:start + T * FS].reshape(T, FS) * np.hanning(FS)
    power = np.abs(np.fft.rfft(seg, axis=1)) ** 2
    freqs = np.fft.rfftfreq(FS, 1.0 / FS)
    return np.log(np.stack([power[:, (freqs >= lo) & (freqs < hi)].mean(1) for lo, hi in bands], 1) + 1e-12)


def prefix_z(x, n):
    med = np.median(x[:n], 0)
    return (x - med) / (1.4826 * np.median(np.abs(x[:n] - med), 0) + 1e-8)


def eeg_run(entry, markers, args, until=None):
    import mne
    raw = mne.io.read_raw_brainvision(entry['vhdr'], preload=False, verbose='error')
    fs = raw.info['sfreq']
    first, tr_len = int(markers[0]), int(round(np.median(np.diff(markers))))
    stop = raw.n_times if until is None else min(raw.n_times, first + int(until * fs))
    T = int((stop - first) // fs)
    dec = int(round(fs / FS))
    filt = signal.sosfiltfilt if args.offline else signal.sosfilt
    lowpass, highpass = signal.butter(4, 40.0, fs=fs, output='sos'), signal.butter(4, 100.0, 'highpass', fs=fs, output='sos')
    delay = 0 if args.offline else int(round(np.mean(signal.group_delay(signal.sos2tf(lowpass), w=np.arange(1.0, 30.0), fs=fs)[1])))
    start = (first - delay) // dec

    def clean(name):
        x = subtract(raw.get_data(picks=[name], stop=stop)[0] * 1e6, np.asarray(markers, int), tr_len, AAS_EPOCHS, args.offline)
        return filt(lowpass, x)[::dec], filt(highpass, x)

    ecg = filt(signal.butter(2, (5.0, 20.0), 'bandpass', fs=FS, output='sos'), clean('ECG')[0])
    height = 0.5 * np.percentile(np.abs(ecg[start:start + args.history * FS]), 99)
    peaks = beats(ecg, height)
    beat = int(BCG_WINDOW * FS)
    feats, resid, dropout, logvar = [], [], [], []
    for ch in CHANNELS:
        x, hf = clean(ch)
        x = subtract(x, peaks, beat, BCG_BEATS, args.offline)
        feats.append(band_power(x, start, T, BANDS))
        resid.append(np.log((hf[first - delay:first - delay + T * int(fs)].reshape(T, -1) ** 2).mean(1) + 1e-12))
        seg = x[start:start + T * FS].reshape(T, FS)
        dropout.append((seg.std(1) < DROPOUT_UV[0]) | (np.abs(seg).max(1) > DROPOUT_UV[1]))
        logvar.append(np.log(seg[:args.history].var() + 1e-12))
    cwl = np.mean([band_power(clean(name)[0], start, T, ((1.0, 20.0),))[:, 0] for name in CWL], 0)
    y = prefix_z(np.concatenate(feats, 1), args.history)
    logvar = np.array(logvar)
    bad = np.abs(logvar - np.median(logvar)) / (1.4826 * np.median(np.abs(logvar - np.median(logvar))) + 1e-8) > BAD_CHANNEL_Z
    y[:, np.repeat(bad, len(BANDS))] = 0.0
    q = np.stack([np.maximum(prefix_z(np.mean(resid, 0), args.history), 0.0), np.mean(dropout, 0),
                  np.maximum(prefix_z(cwl, args.history), 0.0)], 1)
    return y, q, int(bad.sum())


def rigid_params(affine):
    R, t = affine[:3, :3], affine[:3, 3]
    return np.array([t[0], t[1], t[2], np.arctan2(R[2, 1], R[2, 2]), np.arcsin(-np.clip(R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])


def parcel_labels(ref, affine, cache):
    from nilearn import datasets as nds, image
    from dipy.align.imaffine import AffineRegistration, MutualInformationMetric
    from dipy.align.transforms import AffineTransform3D
    template = nds.load_mni152_template(resolution=2)
    atlas = nds.fetch_atlas_schaefer_2018(n_rois=100, resolution_mm=2, data_dir=cache, verbose=0)
    labels = image.resample_to_img(atlas.maps, template, interpolation='nearest').get_fdata()
    reg = AffineRegistration(metric=MutualInformationMetric(nbins=32, sampling_proportion=0.25), level_iters=[50, 20], sigmas=[3.0, 1.0],
                             factors=[4, 2], verbosity=0)
    mapping = reg.optimize(template.get_fdata(), ref, AffineTransform3D(), None, static_grid2world=template.affine, moving_grid2world=affine,
                           starting_affine='mass')
    return np.rint(mapping.transform_inverse(labels, interpolation='nearest')).astype(int)


def spatial(entry, args):
    import nibabel as nib
    from dipy.align.imaffine import AffineRegistration, MutualInformationMetric
    from dipy.align.transforms import RigidTransform3D
    np.random.seed(args.seed)
    img = nib.load(entry['bold'])
    ref = np.asarray(img.dataobj[..., 0], dtype=np.float32)
    labels = parcel_labels(ref, img.affine, os.path.join(args.cache_dir, 'nilearn')).ravel()
    counts = np.maximum(np.bincount(labels, minlength=101)[1:101], 1)
    reg = AffineRegistration(metric=MutualInformationMetric(nbins=32, sampling_proportion=0.25), level_iters=[10, 5], sigmas=[2.0, 1.0],
                             factors=[4, 2], verbosity=0)
    series, motion, prev = [], [], np.eye(4)
    for v in range(img.shape[3]):
        vol = np.asarray(img.dataobj[..., v], dtype=np.float32)
        if v:
            mapping = reg.optimize(ref, vol, RigidTransform3D(), None, static_grid2world=img.affine, moving_grid2world=img.affine, starting_affine=prev)
            vol, prev = mapping.transform(vol), mapping.affine
        motion.append(rigid_params(prev))
        series.append(np.bincount(labels, vol.ravel(), 101)[1:101] / counts)
    motion = np.array(motion)
    fd = np.concatenate([[0.0], (np.abs(np.diff(motion[:, :3], axis=0)).sum(1) + 50.0 * np.abs(np.diff(motion[:, 3:], axis=0)).sum(1))])
    return np.array(series), motion, fd


def denoise(series, motion, fd, args):
    n0 = max(2, int(args.history / args.tr))
    y = 100.0 * (series / series[:n0].mean(0) - 1.0)
    sos = signal.butter(2, 0.01, 'highpass', fs=1.0 / args.tr, output='sos')
    y = signal.sosfiltfilt(sos, y, axis=0) if args.offline else signal.sosfilt(sos, y, axis=0)
    X = np.column_stack([np.ones(len(y)), motion, fd])
    if args.offline:
        beta = np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ y)
        return y - X[:, 1:] @ beta[1:]
    xx = np.cumsum(X[:, :, None] * X[:, None, :], 0) + np.eye(X.shape[1])
    xy = np.cumsum(X[:, :, None] * y[:, None, :], 0)
    beta = np.linalg.solve(xx, xy)
    return y - np.einsum('nk,nkp->np', X[:, 1:], beta[:, 1:])


def covariates(entry, T):
    u = np.zeros((T, 3))
    u[:, 0] = 1.0
    u[:, 1] = float(entry['task'] == 'GradCPT')
    if entry['task'] != 'GradCPT' and os.path.exists(entry['func_events']):
        events = pd.read_csv(entry['func_events'], sep='\t')
        t = np.arange(T) + 0.5
        for onset, duration in zip(pd.to_numeric(events['onset'], errors='coerce'), pd.to_numeric(events['duration'], errors='coerce')):
            if np.isfinite(onset) and np.isfinite(duration):
                u[(t >= onset) & (t < onset + duration), 2] = 1.0
    return u


def triggers(entry, args):
    import nibabel as nib
    events = pd.read_csv(entry['eeg_events'], sep='\t')
    markers = events.loc[events['trial_type'] == TRIGGER, 'sample'].to_numpy()
    with open(entry['bold_json']) as f:
        slice_mean = float(np.mean(json.load(f).get('SliceTiming', [args.tr / 2.0])))
    with open(entry['vhdr'].replace('_eeg.vhdr', '_eeg.json')) as f:
        fs = float(json.load(f)['SamplingFrequency'])
    times = volume_times(markers / fs, nib.load(entry['bold']).shape[3], args.tr)
    return markers, None if times is None else times - times[0] + slice_mean


def assemble(entry, args, markers, tb, parcels, motion, fd, until=None):
    n_vol = len(tb) if until is None else int(np.sum(tb < until))
    y_e, q_e, n_bad = eeg_run(entry, markers[:len(tb)], args, until)
    T = min(len(y_e), int(np.ceil(tb[n_vol - 1])) + 1)
    return {'u': covariates(entry, T), 'y_e': y_e[:T], 'q_e': q_e[:T], 'tb': tb[:n_vol],
            'y_b': denoise(parcels[:n_vol], motion[:n_vol], fd[:n_vol], args), 'q_b': fd[:n_vol, None]}


def preprocess_run(entry, args):
    if not os.path.exists(entry['bold']):
        return None, 'missing BOLD'
    markers, tb = triggers(entry, args)
    if tb is None:
        return None, 'no scanner triggers' if len(markers) == 0 else 'trigger-volume mismatch'
    parcels, motion, fd = spatial(entry, args)
    run = {**assemble(entry, args, markers, tb, parcels, motion, fd), 'parcels': parcels, 'motion': motion, 'fd': fd}
    return run, 'excessive motion' if np.mean(fd > args.fd_threshold) > args.fd_max_fraction else ''


def included_runs(ws):
    runs = pd.read_csv(ws.data / 'runs.csv', keep_default_na=False)
    return runs[runs['excluded'] == ''].reset_index(drop=True)


def load_run(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def preprocess(args, ws):
    out = ensure_dir(ws.data / 'runs')
    table = ws.data / 'runs.csv'
    done = pd.read_csv(table, keep_default_na=False) if table.exists() and not args.overwrite else pd.DataFrame(columns=['run'])
    rows = done.to_dict('records')
    entries = find_runs(args.data_path)
    for entry in entries:
        if entry['name'] in set(done['run']):
            continue
        path = out / f'{entry["name"]}.npz'
        run, reason = preprocess_run(entry, args)
        if run is not None and reason == '':
            np.savez_compressed(path, **run)
        rows.append({'run': entry['name'], 'sub': entry['sub'], 'task': entry['task'], 'path': str(path), 'excluded': reason,
                     'duration_s': float(len(run['u'])) if run is not None else 0.0})
        pd.DataFrame(rows).to_csv(table, index=False)
        log(f'preprocess: {entry["name"]} {reason or "included"}')
    runs = pd.DataFrame(rows)
    kept = runs[runs['excluded'] == '']
    log(f'preprocess: {len(kept)} of {len(runs)} runs from {kept["sub"].nunique()} participants, {kept["duration_s"].sum() / 3600.0:.1f} h')
    rng = np.random.default_rng(args.seed)
    diffs = []
    lookup = {e['name']: e for e in entries}
    for _ in range(args.causality_checks if len(kept) else 0):
        row = kept.iloc[rng.integers(len(kept))]
        full = load_run(row['path'])
        t1 = float(rng.uniform(args.history + args.attribution, len(full['u'])))
        entry = lookup[row['run']]
        part = assemble(entry, args, triggers(entry, args)[0], full['tb'], full['parcels'], full['motion'], full['fd'], until=t1)
        n_e, n_b = min(len(part['y_e']), int(np.floor(t1))), int(np.sum(full['tb'] < t1))
        diffs.append(max(np.abs(part['y_e'][:n_e] - full['y_e'][:n_e]).max(), np.abs(part['y_b'][:n_b] - full['y_b'][:n_b]).max()))
    save_json({'runs': len(runs), 'included': len(kept), 'participants': int(kept['sub'].nunique()), 'hours': kept['duration_s'].sum() / 3600.0,
               'excluded': runs.loc[runs['excluded'] != '', 'excluded'].value_counts().to_dict(),
               'causality_checks': len(diffs), 'causality_max_abs_diff': max(diffs) if diffs else None}, ws.data / 'preprocess_summary.json')
