"""Healthy pooled 100 ms feature extraction (24 features), Python 3.10+.
No classifier, imputation, PCA, or performance evaluation. Z is already smoothed.
LOSO validation features use only the 59 source subjects to fit population transforms;
full training features use subject-group cross-fitting and save a single population fit.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

# CurrentVelocity is an internal intermediate, not an exported feature.
BASE_FEATURES = ['RMS_TA', 'WL_TA', 'RMS_GAS', 'WL_GAS',
                 'CoactivationDifference_TA_GAS', 'CurrentHeight',
                 'CurrentVelocity', 'CurrentAcceleration', 'CurrentJerk']
SLOPE_MAP = {
    'RMS_TA': 'RMS_Slope_TA',
    'RMS_GAS': 'RMS_Slope_GAS',
    'CurrentVelocity': 'Velocity_Slope',
}
BRANCHES = {
    'TA': ['RMS_TA', 'WL_TA', 'RMS_Slope_TA'],
    'GAS': ['RMS_GAS', 'WL_GAS', 'RMS_Slope_GAS'],
    'Coordination': ['CoactivationDifference_TA_GAS'],
    'Z': ['Velocity_Slope', 'CurrentHeight', 'CurrentJerk', 'CurrentAcceleration'],
}
ORIGINAL_FEATURES = [f for branch in BRANCHES.values() for f in branch]
BRANCHES.update({
    'NKPR': ['NKPR', 'Absolute_NKPR', 'NKPR_Slope'],
    'PPTS': ['PPTS_Early', 'PPTS_Approaching', 'PPTS_TargetA', 'PPTS_TargetB', 'PPTS_TargetDistance_Slope'],
    'NST': ['NST_Magnitude', 'NST_Angle', 'NST_Speed', 'NST_AngularVelocity', 'NST_Curvature'],
})
FEATURES = [f for branch in BRANCHES.values() for f in branch]
TEMPLATE_BINS = [(-300,-250), (-250,-200), (-200,-150), (-150,-100)]
EPS = 1e-12
WINDOW_MS = 100
STEP_MS = 10
REL_GRID = np.arange(-300, 0, STEP_MS)
GROUP = ['subject', 'file', 'leg', 'stance_id']


def extract_features(emg, z, z_valid, z_fs, channels):
    """All operations are within each window; no cross-window or future samples."""
    emg = np.asarray(emg, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    z_valid = np.asarray(z_valid, dtype=bool)
    channels = [str(c).upper() for c in channels]
    if emg.ndim != 3 or emg.shape[1] != 2 or emg.shape[2] < 2:
        raise ValueError(f'Invalid EMG shape: {emg.shape}')
    if sorted(channels) != ['GAS', 'TA']:
        raise ValueError(f'Unexpected channels: {channels}')
    if z.ndim != 2 or z.shape != z_valid.shape or len(z) != len(emg) or z.shape[1] < 4:
        raise ValueError(f'Invalid Z shape/mask: {z.shape}, {z_valid.shape}')
    if not np.isfinite(z_fs) or z_fs <= 0:
        raise ValueError('Invalid Z sampling rate')
    if not np.isfinite(emg).all():
        raise ValueError('Non-finite EMG in preprocessed data')
    ta, gas = emg[:, channels.index('TA')], emg[:, channels.index('GAS')]
    rms_ta = np.sqrt(np.mean(ta**2, axis=1))
    rms_gas = np.sqrt(np.mean(gas**2, axis=1))
    wl_ta = np.abs(np.diff(ta, axis=1)).sum(axis=1)
    wl_gas = np.abs(np.diff(gas, axis=1)).sum(axis=1)
    difference = rms_ta - rms_gas
    # Do not fill missing positions or bridge gaps when calculating derivatives.
    z = np.where(z_valid & np.isfinite(z), z, np.nan)
    height = z[:, -1]
    # Repeated backward finite differences, evaluated at last observed grid point.
    velocity = (z[:, -1] - z[:, -2]) * z_fs
    acceleration = (z[:, -1] - 2*z[:, -2] + z[:, -3]) * z_fs**2
    jerk = (z[:, -1] - 3*z[:, -2] + 3*z[:, -3] - z[:, -4]) * z_fs**3
    return pd.DataFrame(np.column_stack([rms_ta, wl_ta, rms_gas, wl_gas,
                                        difference, height,
                                        velocity, acceleration, jerk]), columns=BASE_FEATURES)


def load_pair(path, split):
    meta = pd.read_csv(path.with_suffix('.csv'), dtype={'subject': str, 'stance_id': str})
    with np.load(path, allow_pickle=False) as d:
        y = d['y']
        n = len(y)
        if y.ndim != 1 or len(meta) != n:
            raise ValueError(f'{path}: inconsistent labels/metadata length')
        if not np.array_equal(meta['window_index'].to_numpy(), np.arange(n)):
            raise ValueError(f'{path}: metadata row ordering mismatch')
        if not np.array_equal(meta['label'].to_numpy(), y):
            raise ValueError(f'{path}: label mismatch')
        if not meta['split'].eq(split).all() or not np.isin(y, [-1,0,1]).all():
            raise ValueError(f'{path}: invalid split or labels')
        ar, pr = float(d['emg_fs']), float(d['z_fs'])
        if not np.isfinite(ar) or ar <= 0 or not np.isfinite(pr) or pr <= 0:
            raise ValueError(f'{path}: invalid sampling rate')
        if d['emg'].shape[-1] != round(ar*WINDOW_MS/1000) or d['z'].shape[-1] != round(pr*WINDOW_MS/1000):
            raise ValueError(f'{path}: expected 100 ms windows')
        if not np.allclose(meta['emg_fs'], ar) or not np.allclose(meta['z_fs'], pr):
            raise ValueError(f'{path}: sampling rate mismatch')
        features = extract_features(d['emg'], d['z'], d['z_valid'], pr, d['channels'])
    if len(features) != len(meta):
        raise ValueError(f'{path}: feature/metadata length mismatch')
    if set(FEATURES + BASE_FEATURES).intersection(meta.columns):
        raise ValueError(f'{path}: feature columns already exist')
    meta.insert(0, 'artifact', path.stem)
    return pd.concat([meta, features], axis=1)


def add_temporal_features(df, history=5):
    """Trailing OLS slopes per stance, using actual decision times in seconds.

    At the beginning use available history (2..history); first row is NaN.
    Do not interpolate missing base features or bridge missing observations.
    Labels are used only for QC, never to compute slopes.
    """
    required = GROUP + ['t', 't_rel_hr_ms', 'label', 'session', 'split']
    if df[required].isna().any().any():
        raise ValueError('Missing window metadata')
    for name in SLOPE_MAP.values():
        df[name] = np.nan
    for key, g in df.groupby(GROUP, sort=False):
        g = g.sort_values('t', kind='mergesort')
        t = g['t'].to_numpy(float)
        rel = g['t_rel_hr_ms'].to_numpy(float)
        expected = np.where(rel < -200, 0, np.where(rel < -100, 1, -1))
        if (not 20 <= len(g) <= len(REL_GRID) or not np.isfinite(t).all()
                or not np.allclose(rel, REL_GRID[-len(g):], atol=1e-4, rtol=0)
                or not np.allclose(np.diff(t)*1000, STEP_MS, atol=1e-4, rtol=0)
                or not np.array_equal(g['label'].to_numpy(), expected)
                or g['session'].nunique() != 1 or g['split'].nunique() != 1):
            raise ValueError(f'{key}: inconsistent offline stance grid/labels')
        values = g[list(SLOPE_MAP)].to_numpy(float)
        slopes = np.full_like(values, np.nan)
        for i in range(1, len(g)):
            start = max(0, i-history+1)
            tt = t[start:i+1] - t[i]
            tt -= tt.mean()
            yy = values[start:i+1]
            valid = np.isfinite(yy).all(axis=0)
            slopes[i, valid] = (tt @ yy[:, valid]) / (tt @ tt)
        df.loc[g.index, list(SLOPE_MAP.values())] = slopes
    return df



def trailing_slope(t, x, history):
    out = np.full(len(x), np.nan)
    for i in range(1, len(x)):
        a = max(0, i-history+1)
        tt = t[a:i+1] - t[i]
        tt -= tt.mean()
        yy = x[a:i+1]
        if np.isfinite(yy).all():
            out[i] = tt @ yy / (tt @ tt)
    return out


def lagged_rms(df, lag):
    return df.groupby(GROUP, sort=False)[['RMS_TA','RMS_GAS']].shift(lag).to_numpy(float)


def fit_transform_parameters(df, lag, ridge):
    # df is sorted by stance/time. Never use test labels or test statistics.
    df = df.sort_values(GROUP+['t'])
    x = lagged_rms(df, lag)
    y = df['CurrentVelocity'].to_numpy(float)
    ok = np.isfinite(x).all(axis=1) & np.isfinite(y) & df['label'].isin([0,1]).to_numpy()
    if ok.sum() < 3:
        raise ValueError('Insufficient valid NKPR training rows')
    xm = x[ok].mean(axis=0)
    xs = x[ok].std(axis=0)
    xs = np.where(xs > EPS, xs, 1.)
    xx = (x[ok]-xm)/xs
    ym = y[ok].mean()
    coef = np.linalg.solve(xx.T@xx + ridge*np.eye(2), xx.T@(y[ok]-ym))
    a = df[ORIGINAL_FEATURES].to_numpy(float)
    rel = df['t_rel_hr_ms'].to_numpy(float)
    # Exclude the post-target region from template scaling.
    use = (rel >= -300) & (rel < -100)
    scale = np.nanstd(a[use], axis=0)
    if not np.isfinite(scale).all():
        raise ValueError('A template feature is entirely missing in training')
    scale = np.where(scale > EPS, scale, 1.)
    templates = []
    for lo, hi in TEMPLATE_BINS:
        b = a[(rel >= lo) & (rel < hi)]
        if len(b) == 0 or not np.isfinite(b).any(axis=0).all():
            raise ValueError(f'Template bin {lo}:{hi} lacks valid training observations; inspect CFO-limited windows')
        mu = np.nanmean(b, axis=0)
        if not np.isfinite(mu).all():
            raise ValueError(f'Missing template values in {lo}:{hi}')
        templates.append(mu.tolist())
    rms_scale = np.sqrt(np.mean(df.loc[use,['RMS_TA','RMS_GAS']].to_numpy(float)**2,axis=0))
    rms_scale = np.where(rms_scale > EPS, rms_scale, 1.)
    return dict(x_mean=xm.tolist(), x_scale=xs.tolist(), y_mean=float(ym),
                coef=coef.tolist(), template_scale=scale.tolist(), templates=templates,
                rms_scale=rms_scale.tolist(), lag=lag, ridge=ridge)


def apply_parameters(df, params, history):
    df = df.copy().sort_values(GROUP+['t'])
    x = lagged_rms(df, params['lag'])
    pred = (x-np.array(params['x_mean']))/np.array(params['x_scale']) @ np.array(params['coef']) + params['y_mean']
    df['NKPR'] = df['CurrentVelocity'].to_numpy(float)-pred
    df['Absolute_NKPR'] = df['NKPR'].abs()
    a = df[ORIGINAL_FEATURES].to_numpy(float)
    for name, mu in zip(BRANCHES['PPTS'][:4], params['templates']):
        df[name] = np.linalg.norm((a-np.array(mu))/np.array(params['template_scale']),axis=1)
    for name in ['NKPR_Slope','PPTS_TargetDistance_Slope']+BRANCHES['NST']:
        df[name] = np.nan
    for _, g in df.groupby(GROUP, sort=False):
        t = g['t'].to_numpy(float)
        target = np.minimum(g['PPTS_TargetA'],g['PPTS_TargetB']).to_numpy(float)
        df.loc[g.index,'NKPR_Slope'] = trailing_slope(t,g['NKPR'].to_numpy(float),history)
        df.loc[g.index,'PPTS_TargetDistance_Slope'] = trailing_slope(t,target,history)
        state = g[['RMS_TA','RMS_GAS']].to_numpy(float)/np.array(params['rms_scale'])
        mag = np.linalg.norm(state,axis=1)
        angle = np.where(mag>EPS,np.arctan2(state[:,1],state[:,0]),np.nan)
        dt = np.diff(t)
        delta = np.diff(state,axis=0)
        speed = np.r_[np.nan,np.linalg.norm(delta,axis=1)/dt]
        omega = np.r_[np.nan,np.diff(angle)/dt]
        curvature = np.full(len(g),np.nan)
        u,v = delta[:-1],delta[1:]
        denom = np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)*np.linalg.norm(u+v,axis=1)
        ok = denom > EPS
        cross = np.abs(u[:,0]*v[:,1]-u[:,1]*v[:,0])
        curvature[2:] = np.divide(2*cross,denom,out=np.full(len(denom),np.nan),where=ok)
        df.loc[g.index,BRANCHES['NST']] = np.column_stack([mag,angle,speed,omega,curvature])
    return df


def population_features(train, test, lag, ridge, history, folds, seed=42):
    """Return OOF train, frozen-transform test, and auditable parameters."""
    train = train.sort_values(GROUP+['t']).copy()
    test = test.sort_values(GROUP+['t']).copy()
    subjects = sorted(train.subject.unique())
    if set(subjects) & set(test.subject):
        raise ValueError('Subject leakage')
    k = min(folds, len(subjects))
    if k < 2:
        raise ValueError('At least 3 total subjects needed for subject-level cross-fitting')
    parts, audit = [], []
    for held in np.array_split(np.random.default_rng(seed).permutation(subjects), k):
        mask = train.subject.isin(held)
        fit = train.loc[~mask]
        params = fit_transform_parameters(fit, lag, ridge)
        parts.append(apply_parameters(train.loc[mask], params, history))
        audit.append(dict(fit_subjects=sorted(fit.subject.unique()),
                          transform_subjects=sorted(held.tolist()), parameters=params))
    params = fit_transform_parameters(train, lag, ridge)
    return (pd.concat(parts).sort_index(), apply_parameters(test, params, history).sort_index(),
            dict(fit_subjects=subjects, test_subjects=sorted(test.subject.unique()),
                 full_training_parameters=params, crossfit=audit))


def load_pooled(root, history, expected_subjects):
    manifest = json.loads((root/'dataset_manifest.json').read_text())
    index = pd.read_csv(root/'artifact_manifest.csv', dtype={'subject':str,'artifact':str})
    if index.artifact.duplicated().any() or index.empty:
        raise ValueError('Empty or duplicate artifact manifest')
    expected = set(index.artifact)
    if {p.stem for p in (root/'pooled').glob('*.npz')} != expected or {p.stem for p in (root/'pooled').glob('*.csv')} != expected:
        raise ValueError('Pooled files do not match artifact manifest')
    parts = []
    for row in index.itertuples(index=False):
        df = load_pair(root/'pooled'/f'{row.artifact}.npz', 'pooled')
        if not df.subject.eq(row.subject).all() or len(df)!=row.windows or not df.session.isin([1,2,3]).all():
            raise ValueError(f'{row.artifact}: invalid subject/session/count')
        for key, lab in [('negative',0),('positive',1),('ignored',-1)]:
            if int(df.label.eq(lab).sum()) != int(getattr(row,key)):
                raise ValueError(f'{row.artifact}: label count mismatch')
        if df.stance_id.nunique()!=row.n_stances:
            raise ValueError(f'{row.artifact}: stance count mismatch')
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    subjects = sorted(df.subject.unique())
    if set(subjects)!=set(manifest['subjects']) or len(subjects)!=manifest['n_subjects'] or len(df)!=manifest['counts']['windows']:
        raise ValueError('Dataset manifest mismatch')
    if expected_subjects and len(subjects)!=expected_subjects:
        raise ValueError(f'Expected {expected_subjects} subjects, got {len(subjects)}')
    if len(subjects)<3 or set(df.label)&{0,1}!={0,1}:
        raise ValueError('Insufficient subjects or binary classes')
    if df.duplicated(GROUP+['t']).any():
        raise ValueError('Duplicate pooled windows')
    return add_temporal_features(df, history).sort_values(GROUP+['t']).reset_index(drop=True)


def full_population_features(df, lag, ridge, history, folds, seed):
    subjects = sorted(df.subject.unique())
    parts, audit = [], []
    for held in np.array_split(np.random.default_rng(seed).permutation(subjects), min(folds,len(subjects))):
        mask = df.subject.isin(held)
        fit = df.loc[~mask]
        params = fit_transform_parameters(fit, lag, ridge)
        parts.append(apply_parameters(df.loc[mask], params, history))
        audit.append(dict(fit_subjects=sorted(fit.subject.unique()), transform_subjects=sorted(held.tolist()), parameters=params))
    final = fit_transform_parameters(df, lag, ridge)
    result = pd.concat(parts).sort_index()
    if not result.index.equals(df.index):
        raise ValueError('Cross-fit coverage mismatch')
    return result, dict(fit_subjects=subjects, test_subjects=[], full_training_parameters=final, crossfit=audit)


def write_table(df, dest, split, summary, reports, fold):
    df = df.copy()
    df['split'] = split
    df[FEATURES] = df[FEATURES].replace([np.inf,-np.inf],np.nan)
    columns = [c for c in df if c not in set(FEATURES+BASE_FEATURES)]+FEATURES
    df[columns].to_csv(dest/f'{split}_features.csv',index=False)
    for name in FEATURES:
        reports.append(dict(split=split,feature=name,windows=len(df),missing=int(df[name].isna().sum())))
    summary.append(dict(fold=fold,split=split,subjects=df.subject.nunique(),windows=len(df),negative=int(df.label.eq(0).sum()),positive=int(df.label.eq(1).sum()),ignored=int(df.label.eq(-1).sum()),missing_rows=int(df[FEATURES].isna().any(axis=1).sum()),both_binary_classes=bool(set(df.label)&{0,1}=={0,1})))


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False),encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('healthy_preprocessed_pooled100_cfo300_z30'))
    p.add_argument('--out',type=Path,default=Path('healthy_features_full24_z30'))
    p.add_argument('--mode',choices=['both','validation','full'],default='both')
    p.add_argument('--expected-subjects',type=int,default=60)
    p.add_argument('--slope-history',type=int,default=5)
    p.add_argument('--nkpr-lag-ms',type=int,default=30)
    p.add_argument('--ridge',type=float,default=1.0)
    p.add_argument('--crossfit-folds',type=int,default=5)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if not 2<=args.slope_history<=30 or not 0<=args.nkpr_lag_ms<200 or args.nkpr_lag_ms%STEP_MS or not np.isfinite(args.ridge) or args.ridge<=0 or args.crossfit_folds<2 or args.expected_subjects<0:
        p.error('Invalid feature settings')
    root,out=args.root.resolve(),args.out.resolve()
    if out.exists() and any(out.iterdir()): p.error('Output not empty')
    cfg=json.loads((root/'config.json').read_text())
    if cfg['window_ms']!=WINDOW_MS or cfg['step_ms']!=STEP_MS or cfg.get('z_smoothing_ms') not in (0,30,50):
        p.error('Preprocessing grid or Z smoothing configuration mismatch')
    df=load_pooled(root,args.slope_history,args.expected_subjects)
    subjects=sorted(df.subject.unique())
    out.mkdir(parents=True,exist_ok=True)
    config=dict(branches=BRANCHES,feature_columns=FEATURES,window_ms=WINDOW_MS,step_ms=STEP_MS,slope_history=args.slope_history,nkpr_lag_ms=args.nkpr_lag_ms,ridge=args.ridge,crossfit_folds=args.crossfit_folds,seed=args.seed,template_bins_ms=TEMPLATE_BINS,ignore_label=-1,train_transform='subject-group cross-fit',test_transform='outer training population frozen',validation_transform='outer training population frozen',missing='NaN retained; no imputation',normalization_from_preprocessing=cfg.get('normalization'),alignment=cfg.get('alignment'),internal_intermediate='CurrentVelocity',coactivation_difference='RMS_TA - RMS_GAS',z_smoothing_ms=cfg['z_smoothing_ms'],z_smoothing_method=cfg.get('z_smoothing_method'),preprocessing_config=cfg,mode=args.mode)
    save_json(out/'feature_config.json',config)
    # Cache only unfitted, subject-local features for future nested tuning.
    df.to_csv(out/'base_features.csv',index=False)
    summary=[]
    lag=args.nkpr_lag_ms//STEP_MS
    if args.mode in ('both','validation'):
        for i,held in enumerate(subjects,1):
            mask=df.subject.eq(held)
            tr,va=df.loc[~mask].copy(),df.loc[mask].copy()
            tr['split']='train'; va['split']='validation'
            if set(tr.label)&{0,1}!={0,1}: raise ValueError(f'{held}: training class missing')
            tr,va,params=population_features(tr,va,lag,args.ridge,args.slope_history,args.crossfit_folds,args.seed)
            fold=f'fold_{i:03d}'; dest=out/'folds'/fold; dest.mkdir(parents=True)
            reports=[]
            write_table(tr,dest,'train',summary,reports,fold)
            write_table(va,dest,'validation',summary,reports,fold)
            pd.DataFrame(reports).to_csv(dest/'feature_quality.csv',index=False)
            save_json(dest/'population_parameters.json',params)
            save_json(dest/'fold_info.json',dict(held_out_subject=held,train_subjects=sorted(tr.subject.unique()),validation_subjects=[held],n_train_subjects=tr.subject.nunique(),n_validation_subjects=1))
            print(f'{fold}: train={tr.subject.nunique()} subjects ({len(tr)} windows), validation={held} ({len(va)} windows)',flush=True)
            if set(va.label)&{0,1}!={0,1}: print(f'WARNING: {held} lacks a binary class; validation metrics may be undefined',flush=True)
    if args.mode in ('both','full'):
        full,params=full_population_features(df,lag,args.ridge,args.slope_history,args.crossfit_folds,args.seed)
        dest=out/'full'; dest.mkdir()
        reports=[]
        write_table(full,dest,'train',summary,reports,'full')
        pd.DataFrame(reports).to_csv(dest/'feature_quality.csv',index=False)
        save_json(dest/'population_parameters.json',params)
        save_json(dest/'feature_config.json',config)
        save_json(dest/'training_info.json',dict(train_subjects=subjects,n_train_subjects=len(subjects),validation_subjects=[],purpose='final classifier training only'))
        print(f'Full: {len(subjects)} subjects, {len(full)} windows',flush=True)
    pd.DataFrame(summary).to_csv(out/'feature_summary.csv',index=False)
    save_json(out/'completion.json',dict(mode=args.mode,subjects=subjects,n_features=len(FEATURES),n_windows=len(df)))


if __name__=='__main__':
    main()
