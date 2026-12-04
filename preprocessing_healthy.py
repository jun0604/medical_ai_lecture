"""Healthy HR-aligned offline preprocessing for pooled full-cohort preprocessing only (100 ms; any qualifying session). Python 3.10+.
Install: pip install numpy scipy pandas ezc3d
Run: python preprocessing_healthy_pooled100_zsmooth.py --root data/138_Healthy/138_HealthyPiG_10.05 --out healthy_preprocessed_pooled100_cfo300_z30
"""
import argparse
from pathlib import Path
import pandas as pd
import json
import re, collections
import numpy as np, ezc3d
from scipy.signal import butter, sosfilt, sosfiltfilt

MUSCLES = ['TA', 'GAS']
MUSCLE_KEYS = ('RTA', 'RGAS', 'LTA', 'LGAS')
def is_static(fname):
    f = fname.lower()
    return 'cal' in f or bool(re.search(r'\(\s*0\s*\)\.c3d$', f))


def natural_key(s):
    return [int(t) if t.isdigit() else t.casefold() for t in re.split(r'(\d+)', s)]


def read_trial(path):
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
    # Healthy notebook: strip Voltage./Raw. from every analog label; exact names only.
    names = [str(v).replace('Voltage.', '').replace('Raw.', '').strip()
             for v in p['ANALOG']['LABELS']['value']]
    emg, src = {}, {}
    for k in MUSCLE_KEYS:
        if names.count(k) != 1:
            continue
        pos = names.index(k)
        x = an[pos].astype(float)
        if np.isfinite(x).all() and np.std(x) > 0:
            emg[k] = x
            src[k] = (pos+1, 'exact_label', names[pos])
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
MIN_CFO_HR_MS = MIN_PRE_MS
# Maximum lookback is 400 ms; only 300 ms is mandatory.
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
    pattern = re.compile(r'^SUBJ.*?\s*\(\s*([123])\s*\)$', re.I)
    for subject in sorted(root.glob('SUBJ*'), key=lambda p: natural_key(p.name)):
        if not subject.is_dir():
            continue
        files = []
        for p in subject.rglob('*'):
            if not p.is_file() or p.suffix.lower() != '.c3d' or is_static(p.name):
                continue
            m = pattern.fullmatch(p.stem.strip())
            if m:
                files.append((int(m.group(1)), p))
        files.sort(key=lambda x: (x[0], x[1].as_posix().casefold()))
        counts = collections.Counter(n for n, _ in files)
        if any(v > 1 for v in counts.values()):
            print(f'{subject.name}: skipped (duplicate session number)')
            continue
        print(f'{subject.name}: {len(files)} walking C3D files found')
        for num, p in files:
            yield dict(subject=subject.name, file=p.relative_to(subject).as_posix(),
                       trial_number=num, session=num, split='pooled', path=str(p))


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
            r['n_negative'] = 0
            r['n_positive'] = 0
            r['n_ignored'] = 0
            r['saved'] = False
            r['hr_pct_stance'] = 100*(h['hr']-h['fs'])/(h['fo']-h['fs'])
            r['peak_at_edge'] = not 5 <= r['hr_pct_stance'] <= 95
            yield r


def fit_normalization(tr):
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
    z = tr.get('heel_smoothed', tr['heel'])[leg]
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


def write_artifact_manifest(out, summaries, expected_subjects=60):
    """Validate and index preprocessed artifacts only."""
    df = pd.DataFrame(summaries)
    subjects = sorted(df.subject.unique().tolist(), key=natural_key)
    if expected_subjects and len(subjects) != expected_subjects:
        raise ValueError(f'Expected {expected_subjects} eligible subjects, got {len(subjects)}; inspect subject_qc.csv')
    if df.artifact.duplicated().any():
        raise ValueError('Duplicate pooled artifacts')
    counts = df.groupby('subject')[['windows','negative','positive','ignored','n_stances']].sum()
    if (counts[['negative','positive']].sum() == 0).any():
        raise ValueError('Full cohort lacks a binary class')
    for row in df.itertuples(index=False):
        base = out / 'pooled' / row.artifact
        meta = pd.read_csv(base.with_suffix('.csv'), dtype={'subject':str,'stance_id':str})
        with np.load(base.with_suffix('.npz'), allow_pickle=False) as data:
            y = data['y']
            if (len(meta) != row.windows or not meta.subject.eq(row.subject).all()
                or not meta.split.eq('pooled').all() or not meta.session.isin([1,2,3]).all()
                or not np.array_equal(meta.label.to_numpy(), y)
                or not np.array_equal(meta.window_index.to_numpy(), np.arange(len(meta)))
                or len(data['emg']) != len(meta) or len(data['z']) != len(meta)):
                raise ValueError(f'Invalid pooled artifact: {base}')
    df.assign(npz_path='pooled/'+df.artifact+'.npz',csv_path='pooled/'+df.artifact+'.csv').to_csv(out/'artifact_manifest.csv',index=False)
    manifest = dict(n_subjects=len(subjects), subjects=subjects,
                    counts={k:int(v) for k,v in counts.sum().items()},
                    data_directory='pooled', artifact_manifest='artifact_manifest.csv',
                    preprocessing_only=True)
    (out/'dataset_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'Preprocessed: {len(subjects)} subjects; {manifest["counts"]["windows"]} windows')
    return manifest


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('data/138_Healthy/138_HealthyPiG_10.05'))
    ap.add_argument('--out',type=Path,default=Path('healthy_preprocessed_pooled100_cfo300_z30'))
    ap.add_argument('--expected-subjects', type=int, default=60, help='0 disables exact cohort-size check')
    ap.add_argument('--z-smoothing-ms', type=int, choices=[0,30,50], default=30, help='Trailing Z mean duration; 0 retains original signal')
    args=ap.parse_args(); root=args.root.resolve(); out=args.out.resolve()
    if args.expected_subjects < 0: ap.error("Invalid expected subjects")
    if not root.is_dir(): ap.error(f'Root not found: {root}')
    if out.exists() and any(out.iterdir()):
        ap.error('Output is not empty; choose a new --out to avoid stale files')
    out.mkdir(parents=True,exist_ok=True)
    inv=list(inventory(root))
    if not inv: ap.error('No SUBJ*/SUBJ* (1), (2), or (3).c3d files found')
    pd.DataFrame(inv).to_csv(out/'session_inventory.csv',index=False)
    errors=[]; stances=[]; maps=[]; norms=[]; summaries=[]; subject_qc=[]
    for subj, group in pd.DataFrame(inv).groupby('subject',sort=False):
        recs=group.sort_values('session').to_dict('records')
        trials={}; rows=[]
        for rec in recs:
            try:
                tr=read_trial(rec['path'])
                if tr is None: raise ValueError('No gait events or analog data')
                tr['heel_smoothed'] = {leg: smooth_z_causal(z, tr['pr'], args.z_smoothing_ms) for leg,z in tr['heel'].items()}
                trials[rec['file']]=tr
                for k,(pos,how,name) in tr['emg_src'].items():
                    maps.append(dict(subject=subj,file=rec['file'],muscle=k,position=pos,method=how,saved_label=name))
                rows.extend(stance_rows(rec,tr))
            except Exception as e:
                errors.append(dict(subject=subj,file=rec['file'],reason=str(e)))
        stances.extend(rows)
        # Choose the earliest session with complete bilateral stances under
        # its own normalization. No session number is mandatory.
        reference = None
        params = None
        for rec in recs:
            if rec['file'] not in trials:
                continue
            try:
                candidate = fit_normalization(trials[rec['file']])
                candidate_cache = {}
                valid_legs = set()
                for h in rows:
                    if not h['use'] or h['file'] != rec['file']:
                        continue
                    windows = list(extract_windows(trials[rec['file']], h, candidate, candidate_cache))
                    if valid_stance_windows(windows, trials[rec['file']], h):
                        valid_legs.add(h['leg'])
                if valid_legs == {'L', 'R'}:
                    reference, params = rec, candidate
                    break
            except Exception as e:
                errors.append(dict(subject=subj,file=rec['file'],reason=f'Normalization candidate: {e}'))
        if reference is None:
            for r in rows:
                r['use'] = False
                r['cond_both_legs'] = False
                r['exclusion_reason'] = ';'.join(filter(None, [r['exclusion_reason'], 'no_complete_bilateral_reference_session']))
            subject_qc.append(dict(subject=subj,n_stances=0,n_left=0,n_right=0,n_s1=0,n_s2=0,n_s3=0,
                                   n_valid_sessions=0,reference_session=None,legs='',bilateral=False,eligible=False,
                                   reason='no_complete_bilateral_reference_session'))
            errors.append(dict(subject=subj,file='',reason='No session with complete bilateral stances'))
            continue
        norms.extend(dict(subject=subj,file=reference['file'],session=reference['session'],muscle=k,**v) for k,v in params.items())
        buckets={}
        signal_cache={}
        for h in rows:
            if not h['use']: continue
            try:
                windows=list(extract_windows(trials[h['file']],h,params,signal_cache))
                h['n_windows_extracted']=len(windows)
                counts=collections.Counter(m['label'] for _,_,m in windows)
                h['n_negative'], h['n_positive'], h['n_ignored'] = counts[0], counts[1], counts[-1]
                # Only the CFO/recording-limited leading negative windows may be absent.
                if not valid_stance_windows(windows, trials[h['file']], h):
                    h['use']=False
                    h['exclusion_reason']='incomplete_windows_or_missing_reference_normalization'
                    continue
                for x,z,m in windows:
                    m['normalization_session'] = reference['session']
                    key=(m['split'],m['emg_fs'],m['z_fs'],x.shape[-1],len(z))
                    b=buckets.setdefault(key,([],[],[])); b[0].append(x); b[1].append(z); b[2].append(m)
            except Exception as e:
                h['use']=False
                h['exclusion_reason']='window_extraction_error'
                errors.append(dict(subject=subj,file=h['file'],stance_id=h['stance_id'],reason=str(e)))
        # All eligible subjects are retained for final training.
        valid_rows = [r for r in rows if r['use']]
        legs = {r['leg'] for r in valid_rows}
        bilateral = legs == {'L', 'R'}
        for r in rows:
            r['cond_both_legs'] = bilateral
            r['normalization_session'] = reference['session']
        n_stances = len(valid_rows)
        eligible = bool(n_stances and bilateral)
        subject_qc.append(dict(subject=subj,n_stances=n_stances,
                               n_left=sum(r['leg']=='L' for r in valid_rows),
                               n_right=sum(r['leg']=='R' for r in valid_rows),
                               n_s1=sum(r['session']==1 for r in valid_rows),
                               n_s2=sum(r['session']==2 for r in valid_rows),
                               n_s3=sum(r['session']==3 for r in valid_rows),
                               n_valid_sessions=len({r['session'] for r in valid_rows}),reference_session=reference['session'],
                               n_negative=sum(r['n_negative'] for r in valid_rows),
                               n_positive=sum(r['n_positive'] for r in valid_rows),
                               n_ignored=sum(r['n_ignored'] for r in valid_rows),
                               n_zero_negative_stances=sum(r['n_negative']==0 for r in valid_rows),
                               both_binary_classes=any(r['n_negative']>0 for r in valid_rows),
                               legs=''.join(sorted(legs)),bilateral=bilateral,eligible=eligible,
                               reason='' if eligible else 'missing_bilateral_pooled_stances'))
        if not eligible:
            errors.append(dict(subject=subj,file=reference['file'],reason='Missing complete bilateral pooled stances'))
            for r in rows:
                if r['use']:
                    r['use']=False
                    r['exclusion_reason']='subject_not_eligible_bilateral_pooled'
            continue
        for j,(key,(xs,zs,meta)) in enumerate(buckets.items()):
            split,ar,pr,_,_=key
            # Keep -1 in pooled data; exclude it only when fitting classifiers.
            if not meta: continue
            dest=out/split; dest.mkdir(exist_ok=True)
            stem=f'{subj}_{j:02d}'
            X=np.stack(xs); Z=np.stack(zs); y=np.array([m['label'] for m in meta],dtype=np.int8)
            np.savez_compressed(dest/(stem+'.npz'),emg=X,z=Z,z_valid=np.isfinite(Z),y=y,emg_fs=ar,z_fs=pr,channels=np.array(MUSCLES))
            df=pd.DataFrame(meta); df.insert(0,'window_index',np.arange(len(df))); df.to_csv(dest/(stem+'.csv'),index=False)
            summaries.append(dict(subject=subj,split=split,artifact=stem,n_stances=len({m['stance_id'] for m in meta}),windows=len(y),negative=int((y==0).sum()),positive=int((y==1).sum()),ignored=int((y==-1).sum()),emg_fs=ar,z_fs=pr))
        for r in rows:
            r['saved']=bool(r['use'])
        print(f"{subj}: saved {n_stances} pooled complete stances ({sum(r['n_windows_extracted'] for r in valid_rows)} windows)")
    for name,records in [('healthy_stances',stances),('healthy_channel_mapping',maps),('reference_normalization',norms),('split_summary',summaries),('errors',errors),('subject_qc',subject_qc)]:
        pd.DataFrame(records).to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    (out/'config.json').write_text(json.dumps(dict(window_ms=WIN_MS,step_ms=STEP_MS,negative_start_ms=-NEGATIVE_START_MS,positive_start_ms=-LEAD_MS,ignore_start_ms=-EXCLUDE_LAST_MS,min_pre_hr_ms=MIN_PRE_MS,min_cfo_hr_ms=MIN_PRE_MS,alignment='HR-aligned offline',min_windows_per_stance=20,max_windows_per_stance=EXPECTED_WINDOWS,negative_windows_range=[0,10],positive_windows_per_stance=10,ignored_windows_per_stance=10,allow_pre_cfo_input=False,retain_ignore=True,require_bilateral_pooled=True,minimum_qualifying_sessions=1,require_bilateral_reference_session=True,split_protocol='pooled only; no train/validation/test split',expected_subjects=args.expected_subjects,normalization='earliest qualifying bilateral session per anatomical muscle RMS and DC; reference chosen using stance QC within each subject',z='ipsilateral HEE native Z coordinate',z_smoothing_ms=args.z_smoothing_ms,z_smoothing_method='causal trailing moving average; contiguous valid runs; rounded native sample count; partial startup history; 0 disables',z_smoothing_scope='continuous recording before segmentation; may use earlier pre-CFO history',emg_smoothing=False,reflection_padding=False,interval='[t-100ms,t)'),indent=2))
    if not summaries: raise SystemExit('No pooled outputs; inspect errors.csv')
    write_artifact_manifest(out, summaries, args.expected_subjects)

if __name__=='__main__':
    main()
