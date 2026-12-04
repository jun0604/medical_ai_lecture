"""Patient-wise stroke feature extraction using one frozen full-healthy model bundle.
Python 3.10+, numpy, pandas. No classifier fitting, PCA transform or inference.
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


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def validate_parameters(params, cfg):
    shapes = {'x_mean': (2,), 'x_scale': (2,), 'coef': (2,),
              'y_mean': (), 'template_scale': (11,), 'templates': (4, 11),
              'rms_scale': (2,)}
    for name, shape in shapes.items():
        a = np.asarray(params[name], dtype=float)
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f'Invalid frozen parameter: {name}')
        if name.endswith('_scale') and (a <= 0).any():
            raise ValueError(f'Nonpositive scale: {name}')
    lag = params['lag']
    if not isinstance(lag, int) or not 0 <= lag < 20 or lag*STEP_MS != cfg['nkpr_lag_ms']:
        raise ValueError('NKPR lag mismatch')
    if not np.isclose(params['ridge'], cfg['ridge']):
        raise ValueError('NKPR ridge mismatch')


MODEL_FILES = {name: name + '.joblib' for name in ('LDA','LightGBM','LogisticRegression','RBF-SVM')}
MODEL_FILES.update({'TabM': 'TabM.pt', 'TabPack': 'TabPack.pt',
                    'RealMLP-TD-S': 'RealMLP-TD-S.joblib', 'EDL-MLP': 'EDL-MLP.pt'})


def validate_saved_bundle(folder):
    """Validate the source layout without loading or executing model binaries."""
    path = folder/'transform_parameters.json'
    cfg = read_json(path)
    if cfg['features'] != FEATURES:
        raise ValueError(f'{folder}: classifier feature order mismatch')
    for key in ('median','scaler_mean','scaler_scale'):
        a = np.asarray(cfg[key], dtype=float)
        if a.shape != (len(FEATURES),) or not np.isfinite(a).all():
            raise ValueError(f'{folder}: invalid {key}')
        if key == 'scaler_scale' and np.any(a <= 0):
            raise ValueError(f'{folder}: nonpositive scaler scale')
    components = cfg['pca_components']
    if components is None:
        if cfg['pca_mean'] is not None:
            raise ValueError(f'{folder}: unexpected PCA mean')
        dim = len(FEATURES)
    else:
        a = np.asarray(components, dtype=float)
        m = np.asarray(cfg['pca_mean'], dtype=float)
        if a.ndim != 2 or a.shape[1] != len(FEATURES) or not 1 <= a.shape[0] <= len(FEATURES) or not np.isfinite(a).all() or m.shape != (len(FEATURES),) or not np.isfinite(m).all():
            raise ValueError(f'{folder}: invalid PCA parameters')
        dim = a.shape[0]
    manifest = read_json(folder/'model_manifest.json')
    if manifest.get('complete') is not True:
        raise ValueError('Healthy final training is incomplete')
    k = manifest['n_components']
    if type(k) is not int or k != (0 if components is None else dim) or manifest.get('n_classifier_features') != dim:
        raise ValueError(f'{folder}: manifest PCA/classifier dimension mismatch')
    entries = manifest['models']
    if not entries or not set(entries) <= set(MODEL_FILES):
        raise ValueError('Empty or unsupported model manifest')
    models = {}
    for name, entry in entries.items():
        model = (folder/entry['path']).resolve()
        if not model.is_relative_to((folder/'models').resolve()) or model.name != MODEL_FILES[name]:
            raise ValueError(f'Invalid model path: {name}: {model}')
        if entry.get('format') != model.suffix[1:]:
            raise ValueError(f'Invalid model format: {name}')
        if not model.is_file() or model.stat().st_size == 0:
            raise FileNotFoundError(f'{folder}: missing or empty {name} model: {model}')
        models[name] = model
    return path, dim, models


def load_patient(patient_dir):
    tables = {}
    for split in ('calibration', 'test'):
        paths = sorted((patient_dir/split).glob('*.npz'))
        if not paths: raise ValueError(f'No NPZ in {patient_dir/split}')
        if {p.stem for p in paths} != {p.stem for p in (patient_dir/split).glob('*.csv')}:
            raise ValueError(f'{patient_dir}/{split}: NPZ/CSV pairing mismatch')
        df = pd.concat([load_pair(path, split) for path in paths], ignore_index=True)
        if df.duplicated(GROUP+['t']).any(): raise ValueError(f'{split}: duplicate windows')
        session = pd.to_numeric(df.session, errors='raise').to_numpy(float)
        if not np.isfinite(session).all() or not np.equal(session, np.floor(session)).all() or not ((session == 1) if split == 'calibration' else (session >= 2)).all():
            raise ValueError(f'{split}: incorrect session assignment')
        tables[split] = df
    cal, test = tables['calibration'], tables['test']
    if set(cal.subject) != {patient_dir.name} or set(test.subject) != {patient_dir.name}: raise ValueError(f'{patient_dir}: mixed or incorrect patient IDs')
    if set(cal.stance_id) & set(test.stance_id) or set(zip(cal.subject,cal.file)) & set(zip(test.subject,test.file)):
        raise ValueError('Calibration/test stance or file overlap')
    if cal.groupby('subject').file.nunique().gt(1).any(): raise ValueError('Multiple calibration files per patient')
    info = read_json(patient_dir/'patient_info.json')
    if (info['subject'] != patient_dir.name or info['calibration_session'] != 1
            or set(cal.file) != {info['calibration_file']}
            or set(test.file) != set(info['test_files'])
            or set(test.session) != set(info['test_sessions'])
            or len(cal) != info['calibration_windows'] or len(test) != info['test_windows']
            or cal.stance_id.nunique() != info['calibration_stances']
            or test.stance_id.nunique() != info['test_stances']):
        raise ValueError(f'{patient_dir}: patient_info.json mismatch')
    for split, df in tables.items():
        if 'normalization_session' not in df or not df.normalization_session.eq(1).all():
            raise ValueError(f'{patient_dir}/{split}: expected Session 1 normalization')
    return tables, info


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def main():
    import hashlib
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('stroke_preprocessed_patientwise100_cfo300_z30'))
    p.add_argument('--healthy-root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--expected-healthy-subjects', type=int, default=60)
    p.add_argument('--patient', default='all', help='all or exact patient ID')
    args = p.parse_args()
    root, source, out = (x.resolve() for x in (args.root, args.healthy_root, args.out))
    if args.expected_healthy_subjects < 1: p.error('Expected healthy subjects must be positive')
    if out.exists() and any(out.iterdir()): p.error('Output not empty')
    if out == root or out == source or root in out.parents or source in out.parents:
        p.error('Use a separate output directory')
    pre = read_json(root/'config.json')
    cfg = read_json(source/'feature_config.json')
    if cfg != read_json(root/'healthy_feature_config.json'):
        raise ValueError('Stroke preprocessing was not generated with this healthy feature configuration')
    expected = dict(window_ms=100, step_ms=10, negative_start_ms=-300,
                    positive_start_ms=-200, ignore_start_ms=-100, min_cfo_hr_ms=300,
                    emg_smoothing=False, reflection_padding=False,
                    z='ipsilateral HEE native Z coordinate', interval='[t-100ms,t)',
                    alignment='HR-aligned offline')
    hc = cfg['preprocessing_config']
    for key, value in expected.items():
        if pre.get(key) != value or hc.get(key) != value:
            raise ValueError(f'Preprocessing mismatch: {key}')
    for key in ('z_smoothing_ms','z_smoothing_method','z_smoothing_scope'):
        if key not in pre or key not in hc or pre[key] != hc[key]:
            raise ValueError(f'Healthy/stroke smoothing mismatch: {key}')
    if cfg['z_smoothing_ms'] not in (0,30,50) or cfg['z_smoothing_ms'] != pre['z_smoothing_ms'] or cfg['z_smoothing_method'] != pre['z_smoothing_method']:
        raise ValueError('Invalid smoothing configuration')
    if (cfg['feature_columns'] != FEATURES or cfg['branches'] != BRANCHES
        or cfg['window_ms'] != WINDOW_MS or cfg['step_ms'] != STEP_MS
        or cfg['template_bins_ms'] != [list(b) for b in TEMPLATE_BINS]):
        raise ValueError('Incompatible healthy feature definitions')
    history = cfg['slope_history']
    if not isinstance(history,int) or not 2 <= history <= 30: raise ValueError('Invalid slope history')
    payload = read_json(source/'population_parameters.json')
    params = payload['full_training_parameters']
    validate_parameters(params,cfg)
    subjects = payload['fit_subjects']
    if len(subjects) != args.expected_healthy_subjects or len(set(subjects)) != len(subjects) or payload['test_subjects'] != []:
        raise ValueError('Expected a full healthy training parameter set, not a LOSO fold')
    info = read_json(source/'training_info.json')
    manifest = read_json(source/'model_manifest.json')
    if (set(info['train_subjects']) != set(subjects) or info['validation_subjects'] != []
        or set(manifest['train_subjects']) != set(subjects) or manifest.get('complete') is not True):
        raise ValueError('Incomplete or mismatched final model bundle')
    transform_path, dim, models = validate_saved_bundle(source)
    # Raw preprocessing is model-independent: allow a different completed model
    # bundle if the full feature configuration matches exactly (checked above).
    pre_manifest_path = root/'healthy_source_manifest.json'
    if pre_manifest_path.is_file():
        pre_manifest = read_json(pre_manifest_path)
        feature_hash = pre_manifest.get('metadata_sha256', {}).get('feature_config.json')
        # Preprocessing reserializes JSON; compare semantic config above, not bytes.
        current_hash = hashlib.sha256((source/'feature_config.json').read_bytes()).hexdigest()
        if feature_hash and feature_hash != current_hash:
            print('INFO: source feature config bytes differ; semantic equality verified', flush=True)
    print(f'Healthy bundle: {len(models)} models, classifier input={dim}, Z={pre["z_smoothing_ms"]} ms', flush=True)
    patients = sorted(f for f in root.iterdir() if f.is_dir() and (f/'patient_info.json').is_file())
    if args.patient != 'all': patients = [f for f in patients if f.name == args.patient]
    if not patients: p.error('No patient directories found')
    if set(subjects) & {f.name for f in patients}: raise ValueError('Source/target subject IDs overlap')
    # Validate every selected patient against preprocessing reports.
    qc_source = pd.read_csv(root/'subject_qc.csv', dtype={'subject':str})
    eligible = set(qc_source.loc[qc_source.eligible.astype(str).str.lower().eq('true'),'subject'])
    if args.patient == 'all' and {f.name for f in patients} != eligible:
        raise ValueError('Patient folders do not match eligible subject QC')
    if not {f.name for f in patients} <= eligible: raise ValueError('Ineligible patient selected')
    out.mkdir(parents=True,exist_ok=True)
    files = ('population_parameters.json','feature_config.json','transform_parameters.json','model_manifest.json','training_info.json')
    hashes = {}
    for name in files:
        data = (source/name).read_bytes()
        (out/name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    save_json(out/'source_manifest.json',dict(source_directory=str(source),fit_subjects=subjects,
        sha256=hashes,models={name:str(path.resolve()) for name,path in models.items()},
        classifier_input_dimension=dim,pca_components=manifest['n_components'],feature_columns=FEATURES,
        z_smoothing_ms=pre['z_smoothing_ms'],target_transform='frozen full healthy; raw 24 features; PCA deferred',
        output_layout='patient_id/calibration_features.csv and patient_id/test_features.csv'))
    (out/'stroke_preprocessing_config.json').write_bytes((root/'config.json').read_bytes())
    summary, quality, session_summary = [], [], []
    for patient in patients:
        if read_json(patient/'config.json') != pre: raise ValueError(f'{patient}: local preprocessing config mismatch')
        tables, info = load_patient(patient)
        dest = out/patient.name; dest.mkdir()
        (dest/'patient_info.json').write_bytes((patient/'patient_info.json').read_bytes())
        reports=[]
        for split, df in tables.items():
            transformed = apply_parameters(add_temporal_features(df.copy(),history),params,history)
            transformed[FEATURES] = transformed[FEATURES].replace([np.inf,-np.inf],np.nan)
            columns = [c for c in transformed if c not in set(FEATURES+BASE_FEATURES)] + FEATURES
            transformed[columns].to_csv(dest/f'{split}_features.csv',index=False)
            row=dict(subject=patient.name,split=split,windows=len(df),stances=df.stance_id.nunique(),
                     negative=int(df.label.eq(0).sum()),positive=int(df.label.eq(1).sum()),ignored=int(df.label.eq(-1).sum()),
                     both_binary_classes=set(df.label)&{0,1}=={0,1},missing_rows=int(transformed[FEATURES].isna().any(axis=1).sum()))
            summary.append(row)
            if not row['both_binary_classes']: print(f'WARNING {patient.name}/{split}: binary class missing',flush=True)
            for name in FEATURES:
                reports.append(dict(subject=patient.name,split=split,feature=name,windows=len(df),missing=int(transformed[name].isna().sum())))
            for session,g in df.groupby('session'):
                session_summary.append(dict(subject=patient.name,split=split,session=int(session),windows=len(g),stances=g.stance_id.nunique(),negative=int(g.label.eq(0).sum()),positive=int(g.label.eq(1).sum()),ignored=int(g.label.eq(-1).sum())))
        quality.extend(reports)
        pd.DataFrame(reports).to_csv(dest/'feature_quality.csv',index=False)
        pd.DataFrame([r for r in summary if r['subject']==patient.name]).to_csv(dest/'feature_summary.csv',index=False)
        pd.DataFrame([r for r in session_summary if r['subject']==patient.name]).to_csv(dest/'session_summary.csv',index=False)
        print(f"{patient.name}: calibration={len(tables['calibration'])}, test={len(tables['test'])} windows; 24 features",flush=True)
    pd.DataFrame(summary).to_csv(out/'feature_summary.csv',index=False)
    pd.DataFrame(quality).to_csv(out/'feature_quality.csv',index=False)
    pd.DataFrame(session_summary).to_csv(out/'session_summary.csv',index=False)
    save_json(out/'completion.json',dict(complete=True,patients=[p.name for p in patients],n_patients=len(patients),n_features=len(FEATURES),models=list(models),classifier_input_dimension=dim))
    print(f'Completed {len(patients)} patients; one frozen healthy parameter set',flush=True)


if __name__=='__main__':
    main()
