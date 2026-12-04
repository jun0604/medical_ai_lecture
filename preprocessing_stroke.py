"""Stroke HR-aligned offline preprocessing for healthy-to-stroke transfer. Session 1 is calibration only; later sessions are test. Outputs are grouped by patient ID. Python 3.10+.
Install: pip install numpy scipy pandas ezc3d
Run: python preprocessing_stroke_8models.py --root ./50_StrokePiG --healthy-root ./healthy_final_models --out ./stroke_preprocessed_patientwise100_cfo300_z30
"""
import argparse
import hashlib
from pathlib import Path
import pandas as pd
import json
import os, re, glob, collections
import numpy as np, ezc3d
from scipy.signal import butter, sosfilt, sosfiltfilt

SUPPORTED_MODELS = {'LDA', 'RBF-SVM', 'LightGBM', 'LogisticRegression', 'TabM', 'TabPack', 'RealMLP-TD-S', 'EDL-MLP'}


def validate_healthy_bundle(root, healthy, expected_subjects):
    """Check final model metadata only; no weights are loaded during preprocessing."""
    manifest = json.loads((root / 'model_manifest.json').read_text(encoding='utf-8'))
    transform = json.loads((root / 'transform_parameters.json').read_text(encoding='utf-8'))
    population = json.loads((root / 'population_parameters.json').read_text(encoding='utf-8'))
    if manifest.get('complete') is not True:
        raise ValueError('Healthy final training is not complete')
    subjects = manifest['train_subjects']
    if len(subjects) != expected_subjects or len(set(subjects)) != expected_subjects or set(population['fit_subjects']) != set(subjects):
        raise ValueError('Healthy final training / population subject mismatch')
    features = healthy['feature_columns']
    if len(features) != 24 or len(set(features)) != 24 or transform['features'] != features:
        raise ValueError('Healthy feature order or dimension mismatch')
    k = manifest['n_components']
    if type(k) is not int or not 0 <= k <= 24 or manifest['n_classifier_features'] != (k or 24):
        raise ValueError('Invalid classifier / PCA dimension')
    components = transform['pca_components']
    if (k == 0 and components is not None) or (k > 0 and np.asarray(components).shape != (k, 24)):
        raise ValueError('PCA transform dimension mismatch')
    models = manifest['models']
    if not models or not set(models) <= SUPPORTED_MODELS:
        raise ValueError('No saved models or unsupported model names')
    for name, entry in models.items():
        path = (root / entry['path']).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f'Missing or invalid saved model: {name}: {path}')
        expected_suffix = '.pt' if name in {'TabM', 'TabPack', 'EDL-MLP'} else '.joblib'
        if path.suffix != expected_suffix:
            raise ValueError(f'Unexpected saved format for {name}')
    return dict(healthy_root=str(root), models=list(models), n_healthy_subjects=len(subjects),
                pca_components=k, n_classifier_features=manifest['n_classifier_features'],
                metadata_sha256={name: hashlib.sha256((root/name).read_bytes()).hexdigest()
                    for name in ('feature_config.json','population_parameters.json','transform_parameters.json','model_manifest.json')})


MUSCLES = ['TA', 'GAS']
# 뇌졸중 원자료의 표준 EMG 순서 (Voltage.1~16). 이름이 저장된 110개 trial 중 109개가 이 순서
# 1 RERS, 2 LERS, 3 RRF, 4 RVL, 5 RST, 6 RBF, 7 RTA, 8 RGAS, 9 LRF, 10 LVL, 11 LST, 12 LBF, 13 LTA, 14 LGAS, 15·16 예비
STD_POS = {'RTA': 7, 'RGAS': 8, 'LTA': 13, 'LGAS': 14}


def is_static(fname):
    f = fname.lower()
    return ('cal' in f) or f.endswith('(0).c3d')


def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]


def _emg_labels(c3d_params):
    labs = c3d_params['ANALOG']['LABELS']['value']
    idx = [i for i, l in enumerate(labs) if l.startswith('Voltage.') or l.startswith('Raw.')]
    names = [labs[i].replace('Voltage.', '').replace('Raw.', '').strip() for i in idx]
    return idx, names  # analog 행 번호, Voltage 이름 (위치 1부터 = Voltage 채널 순서)


def subject_channel_map(subj_dir, files=None):
    """같은 피험자의 '이름이 제대로 저장된' trial에서 근육별 Voltage 위치(1부터)를 모음 → 최빈값"""
    pos = collections.defaultdict(list)
    for f in (files if files is not None else glob.glob(os.path.join(subj_dir, '*.c3d'))):
        if is_static(os.path.basename(f)):
            continue
        try:
            p = ezc3d.c3d(f)['parameters']
        except Exception:
            continue
        _, names = _emg_labels(p)
        cnt = collections.Counter(names)
        for k in STD_POS:
            if cnt.get(k, 0) == 1:
                pos[k].append(names.index(k) + 1)
    return {k: collections.Counter(v).most_common(1)[0][0] for k, v in pos.items() if v}


def resolve_emg(names, subj_map, mapping):
    """trial 하나에서 RTA·RGAS·LTA·LGAS 가 Voltage 몇 번째인지 결정
    mapping='name'    : 이름이 있을 때만 사용 (기존 방식)
    mapping='position': ① 이름이 정확히 1번 있으면 이름 ② 같은 피험자 다른 trial의 위치 ③ 표준 순서"""
    cnt = collections.Counter(names)
    out = {}
    for k, std in STD_POS.items():
        if cnt.get(k, 0) == 1:
            out[k] = (names.index(k) + 1, 'label')
        elif mapping == 'position':
            if k in subj_map:
                out[k] = (subj_map[k], 'subject_named_trial')
            else:
                out[k] = (std, 'standard_order')
    return out


def read_trial(path, mapping='name', subj_map=None):
    c = ezc3d.c3d(path); p = c['parameters']
    pr = float(p['POINT']['RATE']['value'][0]); ar = float(p['ANALOG']['RATE']['value'][0])
    ev = p.get('EVENT', {})
    if not np.isfinite([pr, ar]).all() or pr <= 20 or ar <= 42 or not ev or 'LABELS' not in ev or ev.get('USED', {}).get('value', [0])[0] == 0:
        return None
    t0 = c['header']['points']['first_frame'] / pr
    markers = [m.split(':')[-1] for m in p['POINT']['LABELS']['value']]
    pts, an = c['data']['points'], c['data']['analogs'][0]
    ankle, heel = {}, {}
    for s in 'RL':
        if s + 'AnkleAngles' in markers:
            a = pts[0, markers.index(s + 'AnkleAngles')].astype(float)
            a[(~np.isfinite(a)) | (a == 0)] = np.nan
            ankle[s] = a
        if s + 'HEE' in markers:
            z = pts[2, markers.index(s + 'HEE')].astype(float)
            z[(~np.isfinite(z)) | (z == 0)] = np.nan
            heel[s] = z
    idx, names = _emg_labels(p)
    res = resolve_emg(names, subj_map or {}, mapping)
    emg, src = {}, {}
    for k, (pos, how) in res.items():
        if 1 <= pos <= len(idx):
            x = an[idx[pos - 1]].astype(float)
            if np.isfinite(x).all() and np.std(x) > 0:
                emg[k] = x; src[k] = (pos, how, names[pos - 1])
    events = {(s, k): [] for s in 'RL' for k in ('FS', 'FO')}
    for lab, ctx, t in zip(ev['LABELS']['value'], ev['CONTEXTS']['value'], (60*np.asarray(ev['TIMES']['value'])[0]+np.asarray(ev['TIMES']['value'])[1])):
        side = {'Left': 'L', 'Right': 'R'}.get(ctx); kind = {'Foot Strike': 'FS', 'Foot Off': 'FO'}.get(lab)
        if side and kind:
            events[(side, kind)].append(float(t))
    for k in events:
        events[k].sort()
    return dict(path=path, pr=pr, ar=ar, t0=t0, ankle=ankle, heel=heel, emg=emg, emg_src=src,
                events=events, t_end=t0 + (pts.shape[2] - 1) / pr, emg_names=names)


def smooth_angle(a, pr):
    ok = np.isfinite(a)
    if ok.mean() < 0.5:
        return None
    i = np.arange(len(a)); x = np.interp(i, i[ok], a[ok])
    return sosfiltfilt(butter(2, 10, fs=pr, output='sos'), x)


def heel_rises_ankle(tr, side):
    """11/10 결정 1: 입각기(같은 발 FS→FO) 중 발목 배측굴곡 최대 시점"""
    other = 'L' if side == 'R' else 'R'
    raw = tr['ankle'].get(side)
    if raw is None:
        return []
    a = smooth_angle(raw, tr['pr'])
    if a is None:
        return []
    pr, t0, ev = tr['pr'], tr['t0'], tr['events']; out = []
    for fs_ in ev[(side, 'FS')]:
        fo = [x for x in ev[(side, 'FO')] if x > fs_]
        if not fo:
            continue
        fo = fo[0]; cfo = [x for x in ev[(other, 'FO')] if fs_ < x < fo]
        i_fs, i_fo = int(round((fs_ - t0) * pr)), int(round((fo - t0) * pr))
        if i_fs < 0 or i_fo >= len(a):
            continue
        k = i_fs + int(np.argmax(a[i_fs:i_fo + 1])); hr = t0 + k / pr
        nfs = [x for x in ev[(side, 'FS')] if x > fs_]
        hz = tr['heel'].get(side)
        heel_miss = 100.0 if hz is None else 100 * float(np.isnan(hz[i_fs:i_fo + 1]).mean())
        out.append(dict(fs=fs_, cfo=cfo[0] if cfo else np.nan, hr=hr, fo=fo, heel_marker_missing_pct=heel_miss,
                        next_fs=nfs[0] if nfs else np.nan, ankle_peak_deg=float(a[k]),
                        angle_missing_pct=100 * float(np.isnan(raw[i_fs:i_fo + 1]).mean())))
    return out


def bandpass_causal(x, fs, dc=None):
    """기존 CSV와 동일: 첫 1초 평균 제거 후 4차 20–450 Hz 인과 대역통과"""
    sos = butter(4, [20, min(450, fs / 2 - 1)], btype='band', fs=fs, output='sos')
    return sosfilt(sos, x - (np.mean(x[:int(fs)]) if dc is None else dc))


WIN_MS = 100
STEP_MS = 10
NEGATIVE_START_MS = 300
LEAD_MS = 200
EXCLUDE_LAST_MS = 100
MIN_PRE_MS = LEAD_MS + WIN_MS
EXPECTED_WINDOWS = NEGATIVE_START_MS // STEP_MS
EPS_MS = 1e-7


def label_at(rel_ms):
    # Decision time, not window start, determines the label.
    if not -NEGATIVE_START_MS <= rel_ms < 0:
        raise ValueError(f'Outside offline decision interval: {rel_ms}')
    if rel_ms >= -EXCLUDE_LAST_MS:
        return -1
    return int(rel_ms >= -LEAD_MS)


def inventory(root):
    pattern = re.compile(
        r'^BWA[\s_-]*(?:\(\s*(\d+)\s*\)|(\d+))$',
        re.IGNORECASE
    )

    for subject in sorted(
        root.glob('TV*'),
        key=lambda p: natural_key(p.name)
    ):
        if not subject.is_dir():
            continue

        files = []

        for p in subject.iterdir():

            if not p.is_file():
                continue

            if p.suffix.lower() != '.c3d':
                continue

            if is_static(p.name):
                continue

            m = pattern.fullmatch(p.stem.strip())

            if m is None:
                continue

            num = int(m.group(1) or m.group(2))

            # 0번 파일 제외
            if num == 0:
                continue

            files.append((num, p))

        # BWA 번호 기준 오름차순 정렬
        files.sort(
            key=lambda x: (
                x[0],
                x[1].name.casefold(),
                x[1].name
            )
        )

        print(
            f'{subject.name}: '
            f'{len(files)} walking C3D files found'
        )

        if any(v > 1 for v in collections.Counter(n for n, _ in files).values()):
            print(f'{subject.name}: skipped (duplicate BWA number)')
            continue
        for i, (num, p) in enumerate(files):
            yield dict(
                subject=subject.name,
                file=p.name,
                bwa_number=num,
                session=i + 1,
                split='calibration' if i == 0 else 'test',
                path=str(p)
            )


def stance_rows(rec, tr):
    for leg in 'RL':
        for h in heel_rises_ankle(tr, leg):
            r = {**rec, 'leg':leg, **h}
            r['stance_id'] = f"{rec['subject']}|{rec['file']}|{leg}|{h['fs']:.6f}"
            r['cond_cfo'] = bool(np.isfinite(h['cfo']))
            r['cfo_hr_interval_ms'] = (h['hr'] - h['cfo']) * 1000
            r['cond_cfo_hr300'] = bool(r['cond_cfo'] and r['cfo_hr_interval_ms'] >= MIN_PRE_MS - EPS_MS)
            r['cond2_data300'] = (h['hr'] - tr['t0']) * 1000 >= MIN_PRE_MS - EPS_MS
            r['cond3_TA_GAS'] = all(leg+m in tr['emg'] for m in MUSCLES)
            r['cond_angle_ok'] = h['angle_missing_pct'] <= 10
            r['cond_marker_ok'] = h['heel_marker_missing_pct'] <= 10
            r['cond_hr_after_cfo'] = bool(r['cond_cfo'] and h['hr'] > h['cfo'])
            conditions = ('cond_cfo','cond_cfo_hr300','cond2_data300','cond3_TA_GAS','cond_angle_ok','cond_marker_ok','cond_hr_after_cfo')
            r['use'] = all(r[k] for k in conditions)
            r['eligible_qc'] = r['use']
            r['exclusion_reason'] = ';'.join(k for k in conditions if not r[k])
            r['n_windows_extracted'] = 0
            r['n_negative'] = r['n_positive'] = r['n_ignored'] = 0
            r['saved'] = False
            r['hr_pct_stance'] = 100*(h['hr']-h['fs'])/(h['fo']-h['fs'])
            r['peak_at_edge'] = not 5 <= r['hr_pct_stance'] <= 95
            yield r


def fit_calibration(tr):
    params = {}
    for k, x in tr['emg'].items():
        dc = float(np.mean(x[:int(tr['ar'])]))
        y = bandpass_causal(x, tr['ar'], dc)
        rms = float(np.sqrt(np.mean(y*y)))
        if np.isfinite(rms) and rms > 1e-12:
            params[k] = dict(dc=dc, rms=rms)
    return params


def smooth_z_causal(z, fs, duration_ms):
    """Trailing mean on contiguous valid samples; never fill or bridge gaps.

    At recording start and after a missing value, use available past samples.
    duration_ms=0 is an exact baseline (no smoothing).
    """
    z = np.asarray(z, dtype=float)
    if duration_ms == 0:
        return z.copy()
    n = max(1, int(np.floor(duration_ms * fs / 1000 + 0.5)))
    out = np.full(z.shape, np.nan, dtype=float)
    valid = np.isfinite(z)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for a, b in zip(edges[::2], edges[1::2]):
        segment = z[a:b]
        end = np.arange(1, len(segment)+1)
        start = np.maximum(0, end-n)
        cs = np.r_[0., np.cumsum(segment, dtype=float)]
        out[a:b] = (cs[end]-cs[start])/(end-start)
    return out


def extract_windows(tr, h, params, cache=None):
    leg = h['leg']; fs = tr['ar']; pr = tr['pr']; t0 = tr['t0']
    if not all(leg+m in params for m in MUSCLES):
        return
    key = (tr['path'], leg)
    if cache is None: cache = {}
    if key not in cache:
        cache[key] = np.stack([bandpass_causal(tr['emg'][leg+m], fs, params[leg+m]['dc']) / params[leg+m]['rms'] for m in MUSCLES])
    sig = cache[key]
    z = tr['heel_smoothed'][leg]
    W = int(round(WIN_MS*fs/1000)); Z = int(round(WIN_MS*pr/1000))
    if min(W,Z)<1 or not np.isclose(W, WIN_MS*fs/1000, atol=1e-7, rtol=0) or not np.isclose(Z, WIN_MS*pr/1000, atol=1e-7, rtol=0):
        raise ValueError("100 ms does not contain an integer number of native-rate samples")
    # Offline HR-aligned decisions: -300, -290, ..., -10 ms.
    # Negative windows are a variable-length suffix of the grid;
    # never use a nominal input interval that begins before CFO or recording start.
    if not np.isfinite(h['cfo']) or (h['hr']-h['cfo'])*1000 < MIN_PRE_MS-EPS_MS:
        return
    for rel in range(-NEGATIVE_START_MS, 0, STEP_MS):
        t = h['hr'] + rel/1000
        if t-WIN_MS/1000 < max(h['cfo'], t0)-EPS_MS/1000:
            continue
        i1 = int(np.ceil((t-t0)*fs-1e-8)); j1 = int(np.ceil((t-t0)*pr-1e-8))
        if i1<W or j1<Z or i1>sig.shape[1] or j1>len(z): continue
        # Actual first sample must not precede CFO; no sample at/after decision.
        if min(t0+(i1-W)/fs, t0+(j1-Z)/pr) < h['cfo']-EPS_MS/1000:
            continue
        x = sig[:,i1-W:i1]; zz = z[j1-Z:j1]
        if not np.isfinite(x).all() or not np.isfinite(zz).any(): continue
        yield x.astype('float32'), zz.astype('float32'), dict(
            stance_id=h['stance_id'], subject=h['subject'], file=h['file'], leg=leg,
            session=h['session'], split=h['split'], t=t, t_rel_hr_ms=rel,
            label=label_at(rel), cfo_hr_interval_ms=(h['hr']-h['cfo'])*1000, t_since_cfo_ms=(t-h['cfo'])*1000,
            t_since_fs_ms=(t-h['fs'])*1000, emg_fs=fs, z_fs=pr,
            emg_start=t0+(i1-W)/fs, z_start=t0+(j1-Z)/pr,
            z_missing_count=int((~np.isfinite(zz)).sum()))



def valid_stance_windows(windows, tr, h):
    """Require every available nominal grid point; only leading negatives may be absent."""
    start = max(h['cfo'], tr['t0'])
    expected = [rel for rel in range(-NEGATIVE_START_MS, 0, STEP_MS)
                if h['hr'] + (rel-WIN_MS)/1000 >= start-EPS_MS/1000]
    actual = [m['t_rel_hr_ms'] for _, _, m in windows]
    counts = collections.Counter(m['label'] for _, _, m in windows)
    return (actual == expected and counts[1] == 10 and counts[-1] == 10
            and 0 <= counts[0] <= 10)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('50_StrokePiG'))
    ap.add_argument('--out',type=Path,default=None)
    ap.add_argument('--require-bilateral-calibration', '--require-bilateral-train', dest='require_bilateral_calibration', action='store_true', help='Optional original requirement: both legs must have complete calibration stances')
    ap.add_argument('--healthy-root', type=Path, required=True, help='Completed healthy final model directory (any supported model subset, any PCA dimension)')
    ap.add_argument('--expected-healthy-subjects', type=int, default=60)
    args=ap.parse_args(); root=args.root.resolve()
    if args.expected_healthy_subjects < 1: ap.error('Expected healthy subjects must be positive')
    source = args.healthy_root.resolve() / 'feature_config.json'
    try:
        healthy = json.loads(source.read_text(encoding='utf-8'))
        bundle = validate_healthy_bundle(source.parent, healthy, args.expected_healthy_subjects)
        pre = healthy['preprocessing_config']
        expected = dict(window_ms=WIN_MS, step_ms=STEP_MS, negative_start_ms=-NEGATIVE_START_MS,
                        positive_start_ms=-LEAD_MS, ignore_start_ms=-EXCLUDE_LAST_MS,
                        min_cfo_hr_ms=MIN_PRE_MS, emg_smoothing=False, reflection_padding=False,
                        z='ipsilateral HEE native Z coordinate', interval='[t-100ms,t)')
        for key, value in expected.items():
            if pre.get(key) != value:
                raise ValueError(f'Healthy preprocessing mismatch: {key}: {pre.get(key)!r} != {value!r}')
        duration = pre['z_smoothing_ms']
        method = 'causal trailing moving average; contiguous valid runs; rounded native sample count; partial startup history; 0 disables'
        if duration not in (0,30,50) or pre.get('z_smoothing_method') != method:
            raise ValueError('Unsupported healthy Z smoothing configuration')
        if healthy.get('z_smoothing_ms') != duration or healthy.get('z_smoothing_method') != method:
            raise ValueError('Inconsistent healthy feature/preprocessing smoothing configuration')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        ap.error(f'{source}: {exc}')
    out = (args.out or Path(f'stroke_preprocessed_patientwise100_cfo300_z{duration}')).resolve()
    print(f'Healthy preprocessing matched: Z smoothing={duration} ms; PCA={bundle["pca_components"]}; models={bundle["models"]}', flush=True)
    if not root.is_dir(): ap.error(f'Root not found: {root}')
    if out.exists() and any(out.iterdir()):
        ap.error('Output is not empty; choose a new --out to avoid stale files')
    out.mkdir(parents=True,exist_ok=True)
    inv=list(inventory(root))
    if not inv: ap.error('No TV*/BWA<number>*.c3d files found')
    pd.DataFrame(inv).to_csv(out/'session_inventory.csv',index=False)
    errors=[]; stances=[]; maps=[]; norms=[]; summaries=[]; subject_qc=[]
    for subj, group in pd.DataFrame(inv).groupby('subject',sort=False):
        recs=group.sort_values('session').to_dict('records'); calibration=recs[0]
        if len(recs)<2:
            errors.append(dict(subject=subj,file=calibration['file'],reason='No test session')); continue
        smap=subject_channel_map(root/subj, [calibration['path']])
        trials={}; rows=[]
        for rec in recs:
            try:
                tr=read_trial(rec['path'],mapping='position',subj_map=smap)
                if tr is None: raise ValueError('No gait events or analog data')
                tr['heel_smoothed'] = {leg: smooth_z_causal(z, tr['pr'], duration) for leg,z in tr['heel'].items()}
                trials[rec['file']]=tr
                for k,(pos,how,name) in tr['emg_src'].items():
                    maps.append(dict(subject=subj,file=rec['file'],muscle=k,position=pos,method=how,saved_label=name))
                rows.extend(stance_rows(rec,tr))
            except Exception as e:
                errors.append(dict(subject=subj,file=rec['file'],reason=str(e)))
        stances.extend(rows)
        if calibration['file'] not in trials:
            for r in rows:
                r['use']=False
                r['exclusion_reason'] += ';calibration_file_unavailable'
            errors.append(dict(subject=subj,file=calibration['file'],reason='Calibration session unavailable'))
            continue
        params=fit_calibration(trials[calibration['file']])
        norms.extend(dict(subject=subj,file=calibration['file'],session=1,muscle=k,**v) for k,v in params.items())
        buckets={}
        signal_cache={}
        for h in rows:
            if not h['use']: continue
            try:
                windows=list(extract_windows(trials[h['file']],h,params,signal_cache))
                h['n_windows_extracted']=len(windows)
                counts=collections.Counter(m['label'] for _,_,m in windows)
                h['n_negative'], h['n_positive'], h['n_ignored'] = counts[0], counts[1], counts[-1]
                # Same variable-length negative suffix as healthy preprocessing.
                if not valid_stance_windows(windows, trials[h['file']], h):
                    h['use']=False
                    h['exclusion_reason']='incomplete_windows_or_missing_calibration_normalization'
                    continue
                for x,z,m in windows:
                    m['normalization_session'] = 1
                    key=(m['split'],m['emg_fs'],m['z_fs'],x.shape[-1],len(z))
                    b=buckets.setdefault(key,([],[],[])); b[0].append(x); b[1].append(z); b[2].append(m)
            except Exception as e:
                h['use']=False
                h['exclusion_reason']='window_extraction_error'
                errors.append(dict(subject=subj,file=h['file'],stance_id=h['stance_id'],reason=str(e)))
        cal_rows = [r for r in rows if r['use'] and r['split']=='calibration']
        test_rows = [r for r in rows if r['use'] and r['split']=='test']
        cal_legs = {r['leg'] for r in cal_rows}
        for r in rows:
            r['cond_both_legs'] = len(cal_legs)==2
            r['normalization_session'] = 1
        n_cal, n_test = len(cal_rows), len(test_rows)
        cal_neg = sum(r['n_negative'] for r in cal_rows)
        test_neg = sum(r['n_negative'] for r in test_rows)
        eligible = bool(n_cal and n_test and (not args.require_bilateral_calibration or len(cal_legs)==2))
        subject_qc.append(dict(subject=subj,n_calibration_stances=n_cal,n_test_stances=n_test,
            calibration_legs=''.join(sorted(cal_legs)),test_legs=''.join(sorted({r['leg'] for r in test_rows})),
            calibration_negative=cal_neg,calibration_positive=sum(r['n_positive'] for r in cal_rows),
            test_negative=test_neg,test_positive=sum(r['n_positive'] for r in test_rows),
            calibration_both_binary_classes=bool(n_cal and cal_neg),test_both_binary_classes=bool(n_test and test_neg),
            n_test_sessions=len({r['session'] for r in test_rows}),eligible=eligible))
        if eligible and not cal_neg:
            print(f'WARNING {subj}: calibration lacks negative windows; FPR calibration unavailable')
        if not eligible:
            reason='Missing complete calibration/test stances or required bilateral calibration coverage'
            errors.append(dict(subject=subj,file=calibration['file'],reason=reason))
            for r in rows:
                if r['use']:
                    r['use']=False
                    r['exclusion_reason']='subject_not_eligible'
            continue
        # Validate membership before writing any files for this patient.
        all_meta = pd.DataFrame([m for _, _, records in buckets.values() for m in records])
        if set(all_meta.subject) != {subj}:
            raise ValueError(f'{subj}: mixed patient IDs')
        ca = all_meta[all_meta.split.eq('calibration')]
        te = all_meta[all_meta.split.eq('test')]
        if (ca.empty or te.empty or not ca.session.eq(1).all()
                or not te.session.ge(2).all() or set(ca.file) != {calibration['file']}
                or set(ca.file) & set(te.file) or set(ca.stance_id) & set(te.stance_id)
                or all_meta.duplicated(['stance_id','t']).any()):
            raise ValueError(f'{subj}: invalid calibration/test membership')
        patient_dir = out/subj
        patient_dir.mkdir()
        for j,(key,(xs,zs,meta)) in enumerate(buckets.items()):
            split,ar,pr,_,_=key
            # Keep -1 in both splits for later temporal evaluation.
            if not meta: continue
            dest=patient_dir/split; dest.mkdir(exist_ok=True)
            stem=f'{subj}_{j:02d}'
            X=np.stack(xs); Z=np.stack(zs); y=np.array([m['label'] for m in meta],dtype=np.int8)
            np.savez_compressed(dest/(stem+'.npz'),emg=X,z=Z,z_valid=np.isfinite(Z),y=y,emg_fs=ar,z_fs=pr,channels=np.array(MUSCLES))
            df=pd.DataFrame(meta); df.insert(0,'window_index',np.arange(len(df))); df.to_csv(dest/(stem+'.csv'),index=False)
            summaries.append(dict(subject=subj,split=split,artifact=stem,relative_path=(dest/(stem+'.npz')).relative_to(out).as_posix(),n_stances=len({m['stance_id'] for m in meta}),windows=len(y),negative=int((y==0).sum()),positive=int((y==1).sum()),ignored=int((y==-1).sum()),emg_fs=ar,z_fs=pr))
        for r in rows:
            r['saved']=bool(r['use'])
        # Patient-local metadata and normalization, also retained in global reports.
        pd.DataFrame(rows).to_csv(patient_dir/'stroke_stances.csv',index=False)
        pd.DataFrame([r for r in norms if r['subject']==subj]).to_csv(patient_dir/'calibration_normalization.csv',index=False)
        pd.DataFrame([r for r in summaries if r['subject']==subj]).to_csv(patient_dir/'split_summary.csv',index=False)
        group.to_csv(patient_dir/'session_inventory.csv',index=False)
        (patient_dir/'patient_info.json').write_text(json.dumps(dict(
            subject=subj, calibration_session=1, calibration_file=calibration['file'],
            test_sessions=sorted(int(v) for v in te.session.unique()),
            test_files=sorted(te.file.unique().tolist()),
            calibration_windows=len(ca),test_windows=len(te),
            calibration_stances=n_cal,test_stances=n_test,
            calibration_both_binary_classes=bool(cal_neg),
            test_both_binary_classes=bool(test_neg)),indent=2))
        print(f"{subj}: saved {n_cal} calibration + {n_test} test stances ({sum(r['n_windows_extracted'] for r in cal_rows+test_rows)} windows)")
    for name,records in [('stroke_stances',stances),('stroke_channel_mapping',maps),('calibration_normalization',norms),('split_summary',summaries),('errors',errors),('subject_qc',subject_qc)]:
        pd.DataFrame(records).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    (out/'config.json').write_text(json.dumps(dict(
        window_ms=WIN_MS,step_ms=STEP_MS,negative_start_ms=-NEGATIVE_START_MS,
        positive_start_ms=-LEAD_MS,ignore_start_ms=-EXCLUDE_LAST_MS,min_pre_hr_ms=MIN_PRE_MS,
        min_cfo_hr_ms=MIN_PRE_MS,alignment='HR-aligned offline',min_windows_per_stance=20,
        max_windows_per_stance=EXPECTED_WINDOWS,negative_windows_range=[0,10],
        positive_windows_per_stance=10,ignored_windows_per_stance=10,allow_pre_cfo_input=False,
        retain_ignore=True,require_bilateral_calibration=args.require_bilateral_calibration,
        output_layout='patient_id/calibration and patient_id/test',
        split_protocol='first numbered walking trial calibration; all subsequent trials test; no promotion',
        calibration_role='EMG DC/RMS normalization and downstream threshold calibration only; no classifier fitting',
        normalization='session 1 full recording per anatomical muscle RMS and DC; frozen for later sessions',
        z='ipsilateral HEE native Z coordinate', z_smoothing_ms=duration, z_smoothing_method=method,
        z_smoothing_scope=pre.get('z_smoothing_scope'), emg_smoothing=False, reflection_padding=False,
        healthy_feature_config_source=str(source), interval='[t-100ms,t)'),indent=2))
    (out/'healthy_feature_config.json').write_text(json.dumps(healthy, indent=2))
    (out/'healthy_source_manifest.json').write_text(json.dumps(bundle, indent=2), encoding='utf-8')
    if summaries:
        for subject in sorted({r['subject'] for r in summaries}):
            (out/subject/'config.json').write_text((out/'config.json').read_text())
    if not summaries: raise SystemExit('No paired outputs; inspect errors.csv')

if __name__=='__main__':
    main()



