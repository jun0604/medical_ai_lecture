"""Offline healthy-to-stroke evaluation. No fitting of source models or transforms.
Requires training_healthy_zonly_pca4.py in the same directory.
Install matching source-training versions from requirements_healthy_8models.txt plus scipy.
Only load trusted model artifacts. Session 1 selects threshold; later sessions evaluate it.
"""
import argparse, hashlib, json, os, sys, subprocess, time, platform
# Set before importing numerical libraries, only in the dedicated CPU process.
if '--latency-only' in sys.argv:
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
                 'BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[_key] = '1' 
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score, matthews_corrcoef
from training_healthy import FEATURES, ALL_FEATURES, MODELS, META, load_classifier, transform_saved_features, metrics, resolve_device

MODEL_FILES = {name: name + ('.pt' if name in {'TabM','TabPack','EDL-MLP'} else '.joblib') for name in MODELS}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_table(path, subject, split):
    d = pd.read_csv(path, dtype={'subject':str,'stance_id':str})
    if d.empty or not set(META+FEATURES+['normalization_session']) <= set(d):
        raise ValueError(f'{path}: empty or missing columns')
    if d[META].isna().any().any() or set(d.subject)!={subject} or not d.split.eq(split).all():
        raise ValueError(f'{path}: invalid metadata')
    s=d.session.to_numpy(float)
    if not np.isfinite(s).all() or not np.equal(s,np.floor(s)).all() or not ((s==1) if split=='calibration' else (s>=2)).all():
        raise ValueError(f'{path}: wrong session')
    if not d.normalization_session.eq(1).all() or d.duplicated(['stance_id','t']).any():
        raise ValueError(f'{path}: invalid normalization or duplicate windows')
    grid=np.arange(-300,0,10)
    for sid,g in d.groupby('stance_id'):
        g=g.sort_values('t'); rel=g.t_rel_hr_ms.to_numpy(float)
        if (not 20<=len(g)<=30 or not np.allclose(rel,grid[-len(g):],atol=1e-5,rtol=0)
            or not np.allclose(np.diff(g.t)*1000,10,atol=1e-4,rtol=0)
            or not np.array_equal(g.label,np.where(rel < -200,0,np.where(rel < -100,1,-1)))
            or g[['session','file','leg']].nunique().max()!=1):
            raise ValueError(f'{path}: invalid stance {sid}')
    d[FEATURES]=d[FEATURES].apply(pd.to_numeric,errors='raise')
    return d.sort_values(['session','file','leg','stance_id','t']).reset_index(drop=True)


def calibrate(d, p, default, min_windows=6):
    """Exact regional On-time optimum using Session 1 only.

    A region qualifies iff its kth largest probability is >= threshold.
    First qualifying region wins. Search all attainable regional states.
    Tie: fewer Early, closest to source threshold, then higher threshold.
    """
    if not 1 <= min_windows <= 10:
        raise ValueError('Invalid min_windows')
    p = np.asarray(p, dtype=float)
    if len(d) == 0 or p.shape != (len(d),) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid calibration observations')
    data = d[['stance_id','t_rel_hr_ms']].copy()
    data['probability'] = p
    critical = []
    for _, g in data.groupby('stance_id', sort=False):
        rel = g.t_rel_hr_ms.to_numpy()
        prob = g.probability.to_numpy()
        row = []
        for lo, hi in [(-300,-200),(-200,-100),(-100,0)]:
            q = prob[(rel >= lo) & (rel < hi)]
            row.append(np.sort(q)[-min_windows] if len(q) >= min_windows else -np.inf)
        critical.append(row)
    k = np.asarray(critical)
    finite = k[np.isfinite(k)]
    # Include the boundary and the next representable value above it,
    # because the deployed comparator is >=. Keep thresholds in [0,1].
    candidates = np.unique(np.r_[0., 1., default, finite, np.nextafter(finite, np.inf)])
    candidates = candidates[(candidates >= 0) & (candidates <= 1)]
    rows = []
    for t in candidates:
        early = k[:,0] >= t
        on = ~early & (k[:,1] >= t)
        late = ~early & ~on & (k[:,2] >= t)
        missed = ~(early | on | late)
        rows.append(dict(threshold=float(t), n_stances=len(k), n_on_time=int(on.sum()),
                         n_early=int(early.sum()), n_late=int(late.sum()), n_missed=int(missed.sum()),
                         on_time_trigger_rate=on.mean(), early_trigger_rate=early.mean(),
                         late_trigger_rate=late.mean(), missed_trigger_rate=missed.mean()))
    audit = pd.DataFrame(rows)
    if audit.n_on_time.max() == 0:
        # No observed successful operating point: do not tune to an all-missed solution.
        t, status = float(default), 'fallback_no_on_time_candidate'
    else:
        best = min(rows, key=lambda r: (-r['n_on_time'], r['n_early'], abs(r['threshold']-default), -r['threshold']))
        t, status = best['threshold'], 'calibrated'
    audit['selected'] = audit.threshold.eq(t)
    return t, status, audit


def score(d,p,threshold):
    mask=d.label.isin([0,1]).to_numpy(); y=d.label.to_numpy(int)[mask]; p=p[mask]
    pred=(p>=threshold).astype(int)
    m=metrics(y,p,pred)
    m['macro_f1']=f1_score(y,pred,labels=[0,1],average='macro',zero_division=0) if len(np.unique(y))==2 else np.nan
    m['mcc']=matthews_corrcoef(y,pred) if len(np.unique(y))==2 else np.nan
    m['fpr']=1-m['specificity']
    return m



def trigger_events(d, probabilities, threshold, min_windows=6):
    """Offline regional count rule: first kth threshold crossing in each region.
    Counts reset at HR-relative region boundaries; crossings need not be consecutive.
    Target uses the original positive label interval [-200,-100) ms.
    """
    data=d[META].copy()
    data['probability']=np.asarray(probabilities,float)
    rows=[]
    for sid,g in data.groupby('stance_id',sort=False):
        g=g.sort_values('t')
        regions={'early':g[g.t_rel_hr_ms.lt(-200)],
                 'on_time':g[g.t_rel_hr_ms.ge(-200)&g.t_rel_hr_ms.lt(-100)],
                 'late':g[g.t_rel_hr_ms.ge(-100)]}
        hit=None; category='missed'; audit={}
        for region,q in regions.items():
            above=q[q.probability.ge(threshold)]
            audit[f'{region}_available_windows']=len(q)
            audit[f'{region}_above_threshold']=len(above)
            audit[f'{region}_count_eligible']=len(q)>=min_windows
            if hit is None and len(above)>=min_windows:
                hit=above.iloc[min_windows-1]; category=region
        first=g.iloc[0]
        rows.append(dict(subject=first.subject,session=int(first.session),file=first.file,leg=first.leg,stance_id=sid,
            threshold=threshold,min_windows=min_windows,trigger_status=category,
            lead_ms=np.nan if hit is None else -float(hit.t_rel_hr_ms),
            trigger_time_s=np.nan if hit is None else float(hit.t),
            reference_time_s=float(first.t-first.t_rel_hr_ms/1000),
            observation_start_rel_ms=float(first.t_rel_hr_ms),observation_end_rel_ms=float(g.iloc[-1].t_rel_hr_ms),
            n_windows=len(g),**audit))
    return pd.DataFrame(rows)


def trigger_metrics(events):
    n=len(events); counts=events.trigger_status.value_counts(); detected=events.lead_ms.dropna()
    out=dict(n_stances=n,n_triggered=len(detected),trigger_rate=len(detected)/n,
        lead_ms_mean=detected.mean(),lead_ms_std=detected.std(ddof=1),lead_ms_median=detected.median())
    for k in ('on_time','early','late','missed'):
        out['n_'+k]=int(counts.get(k,0)); out[k+'_trigger_rate']=out['n_'+k]/n
    out['n_early_count_eligible']=int(events.early_count_eligible.sum())
    out['early_count_eligible_fraction']=out['n_early_count_eligible']/n
    return out


def holm(p):
    p=np.asarray(p,float); out=np.full(len(p),np.nan); ix=np.flatnonzero(np.isfinite(p)); ix=ix[np.argsort(p[ix])]
    out[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*(len(ix)-np.arange(len(ix)))))
    return out


def positive_probability(model, x, col):
    q=np.asarray(model.predict_proba(x),dtype=float)
    if q.shape!=(len(x),2) or not np.isfinite(q).all() or np.any((q < -1e-7)|(q > 1+1e-7)) or not np.allclose(q.sum(axis=1),1,atol=1e-5):
        raise ValueError('Invalid binary predict_proba output')
    return np.clip(q[:,col],0,1)


def benchmark_cpu(root, source, out, patients, entries, selected_models, dim, args):
    """CPU-only, batch-1 predict_proba latency on actual stroke test inputs.

    Identical seeded patient-balanced sampling for every model. Frozen transform,
    model loading, warm-up, thresholding, and output validation are not timed.
    """
    import torch
    from threadpoolctl import threadpool_limits, threadpool_info
    from importlib.metadata import version, PackageNotFoundError
    if torch.cuda.is_available():
        raise RuntimeError('CPU benchmark must run with CUDA hidden before imports')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    arrays = {}
    for subject in patients:
        table = load_table(root/subject/'test_features.csv', subject, 'test')
        x = np.asarray(transform_saved_features(table, source), dtype=float)
        if x.shape != (len(table), dim) or not np.isfinite(x).all():
            raise ValueError(f'{subject}: invalid frozen test transform')
        arrays[subject] = (x, table)
    # Cycle through shuffled patients for nearly equal contributions, sample a
    # real window (including ignored/late windows) within each patient.
    def sample(n):
        rows, audit = [], []
        while len(rows) < n:
            for subject in rng.permutation(patients):
                x, table = arrays[subject]; i = int(rng.integers(len(x)))
                rows.append(np.ascontiguousarray(x[i:i+1])); r = table.iloc[i]
                audit.append(dict(subject=subject, stance_id=r.stance_id,
                                  t_rel_hr_ms=r.t_rel_hr_ms, label=int(r.label)))
                if len(rows) == n: break
        return rows, audit
    warm, _ = sample(args.latency_warmup)
    inputs, audit = sample(args.latency_repeats)
    pd.DataFrame(audit).assign(repeat=np.arange(1,len(audit)+1)).to_csv(out/'latency_sample_manifest.csv',index=False)
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                cpu = line.split(':',1)[1].strip(); break
    except OSError: pass
    versions = {}
    for pkg in ('numpy','pandas','scikit-learn','lightgbm','torch','tabm','tabpackage','pytabkit','threadpoolctl'):
        try: versions[pkg]=version(pkg)
        except PackageNotFoundError: versions[pkg]=None
    records, raw = [], []
    for name in selected_models:
        print(f'CPU latency: {name}',flush=True)
        base=dict(model=name,device='cpu',batch_size=1,cpu_threads_requested=1,
                  input_dimension=dim,warmup=args.latency_warmup,repeats=args.latency_repeats,
                  cpu=cpu)
        try:
            path=(source/entries[name]['path']).resolve()
            if not path.is_relative_to((source/'models').resolve()) or path.name!=MODEL_FILES[name]:
                raise ValueError('Invalid model path')
            model=load_classifier(path,device='cpu')
            if set(model.classes_)!={0,1}: raise ValueError('Invalid classifier classes')
            # Runtime inference settings only; no model fitting or weight changes.
            for attr in ('n_threads','n_threads_','n_jobs'):
                if hasattr(model,attr): setattr(model,attr,1)
            if name=='RealMLP-TD-S' and str(getattr(model,'device','cpu')) not in ('cpu','None','auto'):
                raise RuntimeError('RealMLP artifact was not saved for CPU; use a CPU-compatible artifact')
            if name in ('TabM','TabPack','EDL-MLP'):
                if str(model.device)!='cpu' or any(p.device.type!='cpu' for p in model.model.parameters()):
                    raise RuntimeError('Model not on CPU')
            def predict(x):
                if name=='LightGBM': return model.predict_proba(x,num_threads=1)
                return model.predict_proba(x)
            with threadpool_limits(limits=1):
                for x in warm:
                    q=predict(x)
                q=np.asarray(q)
                if q.shape!=(1,2) or not np.isfinite(q).all() or not np.allclose(q.sum(1),1,atol=1e-5):
                    raise ValueError('Invalid batch-1 probability output')
                ts=[]
                for x in inputs:
                    t0=time.perf_counter_ns(); q=predict(x); t1=time.perf_counter_ns()
                    ts.append((t1-t0)/1e6)
                observed=torch.get_num_threads()
                pools=threadpool_info()
                if observed!=1 or any(p.get('num_threads',1)>1 for p in pools):
                    raise RuntimeError('Single-thread limit not retained by runtime')
            a=np.asarray(ts)
            records.append(dict(**base,status='ok',mean_ms=a.mean(),std_ms=a.std(ddof=1),
                median_ms=np.median(a),p95_ms=np.percentile(a,95),p99_ms=np.percentile(a,99),
                min_ms=a.min(),max_ms=a.max(),under_10ms_pct=100*np.mean(a<10),
                under_30ms_pct=100*np.mean(a<30),torch_threads_observed=observed,
                model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),error=''))
            raw.extend(dict(model=name,repeat=i+1,latency_ms=v) for i,v in enumerate(ts))
            print(f'  mean={a.mean():.4f} ms, P95={np.percentile(a,95):.4f} ms',flush=True)
        except Exception as exc:
            records.append(dict(**base,status='failed',error=f'{type(exc).__name__}: {exc}'))
            print(f'  FAILED: {exc}',flush=True)
    result=pd.DataFrame(records)
    result.to_csv(out/'inference_latency_cpu.csv',index=False)
    pd.DataFrame(raw,columns=['model','repeat','latency_ms']).to_csv(out/'inference_latency_cpu_raw.csv',index=False)
    (out/'latency_settings.json').write_text(json.dumps(dict(cpu=cpu,platform=platform.platform(),
        python=platform.python_version(),versions=versions,seed=42,patients=patients,
        scope='predict_proba only; precomputed frozen PCA4 inputs; model loaded once',input_features=FEATURES,
        sampling='patient-balanced seeded stroke test windows, including ignored windows',
        warmup=args.latency_warmup,repeats=args.latency_repeats,batch_size=1,
        cpu_threads_requested=1,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        complete=bool(result.status.eq('ok').all())),indent=2))
    if not result.status.eq('ok').all():
        print('WARNING: one or more models failed CPU benchmarking; inspect CSV error column.',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('stroke_features_patientwise24_z50'))
    ap.add_argument('--healthy-root',type=Path,default=Path('healthy_final_models_z50_zonly_pca4'))
    ap.add_argument('--out',type=Path,default=Path('stroke_evaluation_z50_zonly_pca4'))
    ap.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu')
    ap.add_argument('--models',nargs='+',choices=MODELS,default=None,help='Default: all models in the completed healthy manifest')
    ap.add_argument('--patient',default='all')
    ap.add_argument('--min-windows',type=int,default=6,help='Nonconsecutive threshold crossings required within each HR-relative region')
    ap.add_argument('--expected-healthy-subjects',type=int,default=60)
    ap.add_argument('--latency-only',action='store_true',help='Only CPU latency; no repeated clinical evaluation')
    ap.add_argument('--latency-warmup',type=int,default=100)
    ap.add_argument('--latency-repeats',type=int,default=1000)
    args=ap.parse_args()
    if args.latency_warmup<1 or args.latency_repeats<2: ap.error('Warm-up >=1, repeats >=2 required')
    if not 1<=args.min_windows<=10: ap.error('min-windows must be 1..10')
    root,source,out=[x.resolve() for x in (args.root,args.healthy_root,args.out)]
    if out==root or out==source or root in out.parents or source in out.parents or (out.exists() and any(out.iterdir())): ap.error('Use a separate empty output directory')
    manifest=read(source/'model_manifest.json'); provenance=read(root/'source_manifest.json'); completion=read(root/'completion.json')
    if manifest.get('complete') is not True or completion.get('complete') is not True: raise ValueError('Incomplete source or target bundle')
    subjects=manifest['train_subjects']
    if len(set(subjects))!=args.expected_healthy_subjects or len(subjects)!=len(set(subjects)) or set(subjects)!=set(provenance['fit_subjects']): raise ValueError('Healthy membership mismatch')
    # Existing 24-feature stroke CSVs are reused; validate their original metadata
    # independently, then match feature extraction provenance (not old classifier/PCA).
    old_files=('population_parameters.json','feature_config.json','transform_parameters.json','training_info.json','model_manifest.json')
    for name in old_files:
        b=(root/name).read_bytes()
        if hashlib.sha256(b).hexdigest()!=provenance['sha256'][name]:
            raise ValueError(f'Stroke feature provenance mismatch: {name}')
    for name in ('population_parameters.json','feature_config.json','training_info.json'):
        if (source/name).read_bytes()!=(root/name).read_bytes():
            raise ValueError(f'Healthy feature extraction provenance mismatch: {name}')
    if read(source/'feature_config.json')['feature_columns']!=ALL_FEATURES or provenance['feature_columns']!=ALL_FEATURES:
        raise ValueError('Original feature extraction order mismatch')
    if read(source/'transform_parameters.json')['features']!=FEATURES or manifest.get('input_features', FEATURES)!=FEATURES:
        raise ValueError('Expected a healthy Z-only classifier, not a 24-feature classifier')
    source_hashes={name:hashlib.sha256((source/name).read_bytes()).hexdigest() for name in old_files}
    default=float(manifest['probability_threshold'])
    if not 0<=default<=1: raise ValueError('Invalid source threshold')
    patients=completion['patients']
    if len(set(patients))!=len(patients) or set(subjects)&set(patients): raise ValueError('Invalid patient membership')
    if args.patient!='all': patients=[s for s in patients if s==args.patient]
    if not patients: raise ValueError('No selected patients')
    entries=manifest['models']
    if not entries or not set(entries)<=set(MODELS): raise ValueError('Invalid model manifest')
    selected_models=list(dict.fromkeys(args.models or [m for m in MODELS if m in entries]))
    if not set(selected_models)<=set(entries): ap.error(f'Requested models not trained: {sorted(set(selected_models)-set(entries))}')
    transform=read(source/'transform_parameters.json')
    components=transform['pca_components']; k=manifest['n_components']
    dim=len(FEATURES) if components is None else len(components)
    if k!=4 or dim!=4 or manifest['n_classifier_features']!=4 or np.asarray(components).shape!=(4,4):
        raise ValueError('Expected frozen PCA4 fitted on the four Z features')
    for key, shape in [('median',(4,)),('scaler_mean',(4,)),('scaler_scale',(4,)),('pca_mean',(4,)),('pca_components',(4,4))]:
        arr=np.asarray(transform[key],dtype=float)
        if arr.shape!=shape or not np.isfinite(arr).all() or (key=='scaler_scale' and np.any(arr<=0)):
            raise ValueError(f'Invalid frozen transform: {key}')
    if args.latency_only:
        benchmark_cpu(root,source,out,patients,entries,selected_models,dim,args)
        return
    device=resolve_device(args.device) if set(selected_models)&{'TabM','TabPack','EDL-MLP'} else 'cpu'
    models={}; model_hashes={}; model_devices={}
    for name in selected_models:
        path=(source/entries[name]['path']).resolve()
        if not path.is_relative_to((source/'models').resolve()) or path.name!=MODEL_FILES[name]: raise ValueError(f'Invalid model path: {name}')
        if not path.is_file(): raise FileNotFoundError(path)
        print(f'Loading {name}: {path.name}',flush=True)
        models[name]=load_classifier(path,device=device)
        if set(models[name].classes_)!={0,1}: raise ValueError('Invalid classifier classes')
        model_devices[name]=str(getattr(models[name],'device', 'cpu')) if name in {'TabM','TabPack','EDL-MLP','RealMLP-TD-S'} else 'cpu'
        model_hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    out.mkdir(parents=True,exist_ok=True)
    (out/'run_settings.json').write_text(json.dumps(dict(source=str(source),features=str(root),patients=patients,models=list(models),model_sha256=model_hashes,source_sha256=source_hashes,stroke_feature_sha256=provenance['sha256'],input_features=FEATURES,default_threshold=default,calibration='maximize Session 1 regional on-time rate; ties fewer early stances, closest to default then higher; fallback default when no on-time candidate; all calibration stances included',evaluation='HR-aligned offline observed-window trigger evaluation only',min_windows=args.min_windows,consecutive=False,regions_ms=dict(early=[-300,-200],on_time=[-200,-100],late=[-100,0]),region_intervals="left inclusive, right exclusive",trigger_rule="first kth crossing within region; reset at region boundaries; fixed count even when early region is short",trigger_denominator='all saved test stances',lead_summary='detected stances only; confirmation time; no computation latency subtraction',device=device,model_devices=model_devices,pca_components=k,classifier_input_dimension=dim),indent=2))
    all_rows=[]; all_thresholds=[]; session_rows=[]; cal_rows=[]; all_events=[]; all_search=[]
    for subject in patients:
        folder=root/subject; info=read(folder/'patient_info.json')
        ca=load_table(folder/'calibration_features.csv',subject,'calibration'); te=load_table(folder/'test_features.csv',subject,'test')
        if (info['subject']!=subject or info['calibration_session']!=1 or set(ca.file)!={info['calibration_file']} or set(te.file)!=set(info['test_files']) or set(te.session)!=set(info['test_sessions']) or len(ca)!=info['calibration_windows'] or len(te)!=info['test_windows'] or ca.stance_id.nunique()!=info['calibration_stances'] or te.stance_id.nunique()!=info['test_stances'] or set(ca.file)&set(te.file) or set(ca.stance_id)&set(te.stance_id)):
            raise ValueError(f'{subject}: patient metadata mismatch')
        cx=transform_saved_features(ca,source); tx=transform_saved_features(te,source)
        if not np.isfinite(cx).all() or not np.isfinite(tx).all() or cx.shape[1]!=manifest['n_classifier_features'] or tx.shape[1]!=cx.shape[1]: raise ValueError('Invalid frozen transform')
        dest=out/subject; dest.mkdir(); predictions=[]; local=[]; thresholds=[]; local_events=[]; local_search=[]
        mask=ca.label.isin([0,1]).to_numpy(); y=ca.label.to_numpy(int)[mask]
        for name,model in models.items():
            col=list(model.classes_).index(1)
            cp=positive_probability(model,cx,col); tp=positive_probability(model,tx,col)
            if not np.isfinite(np.r_[cp,tp]).all() or np.any((np.r_[cp,tp]<0)|(np.r_[cp,tp]>1)): raise ValueError('Invalid probability')
            thr,status,search=calibrate(ca,cp,default,args.min_windows)
            search=search.assign(subject=subject,model=name)
            local_search.append(search); all_search.append(search)
            selected=search.loc[search.selected].iloc[0]
            cal_f1=score(ca,cp,thr)['f1']
            entry=dict(subject=subject,model=name,default_threshold=default,calibrated_threshold=thr,status=status,calibration_f1=cal_f1,calibration_on_time_rate=float(selected.on_time_trigger_rate),calibration_early_rate=float(selected.early_trigger_rate),calibration_late_rate=float(selected.late_trigger_rate),calibration_missed_rate=float(selected.missed_trigger_rate),n_calibration_stances=int(selected.n_stances),n_threshold_candidates=len(search),n_calibration_negative=int((y==0).sum()),n_calibration_positive=int((y==1).sum()))
            thresholds.append(entry); all_thresholds.append(entry)
            for condition,t in [('direct',default),('calibrated',thr)]:
                events=trigger_events(te,tp,t,args.min_windows).assign(model=name,condition=condition)
                local_events.append(events); all_events.append(events)
                row=dict(subject=subject,model=name,condition=condition,threshold=t,calibration_status=status,**score(te,tp,t),**trigger_metrics(events)); local.append(row); all_rows.append(row)
                cal_rows.append(dict(subject=subject,model=name,condition=condition,threshold=t,**score(ca,cp,t),**trigger_metrics(trigger_events(ca,cp,t,args.min_windows))))
                for session,g in te.groupby('session'):
                    session_rows.append(dict(subject=subject,model=name,condition=condition,session=int(session),threshold=t,**score(g,tp[g.index],t),**trigger_metrics(events[events.session.eq(session)])))
            for d,p in [(ca,cp),(te,tp)]:
                predictions.append(d[META].assign(model=name,probability=p,pred_direct=(p>=default).astype(int),pred_calibrated=(p>=thr).astype(int),threshold_direct=default,threshold_calibrated=thr,binary_evaluation=d.label.isin([0,1])))
        pd.concat(local_search,ignore_index=True).to_csv(dest/'threshold_search.csv',index=False)
        pd.concat(local_events,ignore_index=True).to_csv(dest/'stance_trigger_predictions.csv',index=False)
        pd.DataFrame(local).to_csv(dest/'test_metrics.csv',index=False); pd.DataFrame(thresholds).to_csv(dest/'thresholds.csv',index=False)
        pd.concat(predictions,ignore_index=True).to_csv(dest/'window_predictions.csv',index=False)
        print(f'{subject}: calibration={len(ca)}, test={len(te)} windows; {len(models)} frozen models',flush=True)
    pd.concat(all_search,ignore_index=True).to_csv(out/'threshold_search.csv',index=False)
    pd.concat(all_events,ignore_index=True).to_csv(out/'stance_trigger_predictions.csv',index=False)
    df=pd.DataFrame(all_rows); df.to_csv(out/'test_patient_metrics.csv',index=False)
    pd.DataFrame(all_thresholds).to_csv(out/'thresholds.csv',index=False); pd.DataFrame(session_rows).to_csv(out/'test_session_metrics.csv',index=False); pd.DataFrame(cal_rows).to_csv(out/'calibration_metrics.csv',index=False)
    cols=['accuracy','bacc','f1','macro_f1','precision','recall','specificity','fpr','roc_auc','pr_auc','mcc','on_time_trigger_rate','early_trigger_rate','late_trigger_rate','missed_trigger_rate','trigger_rate','lead_ms_mean','lead_ms_std','lead_ms_median','early_count_eligible_fraction']
    summary=df.groupby(['model','condition'])[cols].agg(['mean','std','count']); summary.columns=['_'.join(x) for x in summary.columns]; summary.reset_index().to_csv(out/'test_summary.csv',index=False)
    paired=[]; deltas=[]
    for name,g in df.groupby('model'):
        for metric in ['bacc','f1','macro_f1','accuracy','fpr','on_time_trigger_rate','early_trigger_rate','late_trigger_rate','missed_trigger_rate']:
            w=g.pivot(index='subject',columns='condition',values=metric).dropna(); delta=w.calibrated-w.direct
            for sid,v in delta.items(): deltas.append(dict(subject=sid,model=name,metric=metric,delta=v))
            p=float(wilcoxon(delta).pvalue) if len(delta)>=2 and np.any(delta!=0) else (1. if len(delta)>=2 else np.nan)
            paired.append(dict(model=name,metric=metric,n_pairs=len(delta),mean_delta=delta.mean(),median_delta=delta.median(),p=p))
    stats=pd.DataFrame(paired); stats['p_holm']=holm(stats.p); stats.to_csv(out/'paired_threshold_comparison.csv',index=False); pd.DataFrame(deltas).to_csv(out/'patient_deltas.csv',index=False)
    # Isolated CPU process avoids GPU state and thread-pool changes in evaluation.
    cmd=[sys.executable,str(Path(__file__).resolve()),'--latency-only','--root',str(root),
         '--healthy-root',str(source),'--out',str(out/'cpu_latency'),'--patient',args.patient,
         '--expected-healthy-subjects',str(args.expected_healthy_subjects),
         '--latency-warmup',str(args.latency_warmup),'--latency-repeats',str(args.latency_repeats),
         '--models',*selected_models]
    subprocess.run(cmd,check=True)
    (out/'completion.json').write_text(json.dumps(dict(complete=True,n_patients=len(patients),models=list(models)),indent=2))
    print(summary[[('bacc_mean') if 'bacc_mean' in summary else summary.columns[0]]].to_string())

if __name__=='__main__': main()
