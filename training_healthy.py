"""Healthy LOSO validation then full-data final training. No stroke input.
Python 3.11+; install using requirements_healthy_8models.txt.
Only load trusted model artifacts. See launch_healthy_8models.json.
"""
import argparse, json, time, sys, shutil
import joblib
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, average_precision_score, confusion_matrix)


SEED=42
EXPECTED_STEP_MS=10
EARLY_BOUND_MS=200
NEGATIVE_START_MS=300
LATE_BOUND_MS=100
LABEL_EPS=1e-7
MODELS=['LDA','RBF-SVM','LightGBM','TabM','LogisticRegression','TabPack','RealMLP-TD-S','EDL-MLP']
TORCH_MODELS={'TabM','TabPack','EDL-MLP','RealMLP-TD-S'}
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

PROBABILITY_THRESHOLD=0.50
META=['subject','stance_id','file','leg','t','t_rel_hr_ms','label','session','split']

class TrainMedian:
    # Preserve feature dimensions even when an entire training column is missing: fail explicitly.
    def fit(self,X):
        a=np.asarray(X,dtype=float)
        a=np.where(np.isfinite(a),a,np.nan)
        if np.isnan(a).all(axis=0).any():
            raise ValueError('Feature entirely missing in training branch')
        self.median=np.nanmedian(a,axis=0)
        return self
    def transform(self,X):
        a=np.asarray(X,dtype=float)
        return np.where(np.isfinite(a),a,self.median)

class TabMClassifier:
    def __init__(self,args): self.args=args
    def fit(self,X,y,validation=None,checkpoints=()):
        import torch
        from tabm import TabM
        torch.manual_seed(SEED)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
        self.device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if self.args.device=='auto' else self.args.device)
        self.classes_=np.array([0,1])
        
        x=torch.as_tensor(np.asarray(X),dtype=torch.float32,device=self.device)
        yt=torch.as_tensor(y,dtype=torch.long,device=self.device)
        weights=torch.as_tensor(compute_class_weight('balanced',classes=self.classes_,y=y),dtype=torch.float32,device=self.device)
        self.model=TabM.make(n_num_features=x.shape[1],d_out=2,k=self.args.tabm_k,n_blocks=2,d_block=64,dropout=0.1).to(self.device)
        opt=torch.optim.AdamW(self.model.parameters(),lr=0.002,weight_decay=0.0003)
        self.model.train()
        rng=np.random.default_rng(SEED)
        self.validation_scores = []
        for epoch in range(1,self.args.epochs+1):
            for idx in np.array_split(rng.permutation(len(y)),max(1,int(np.ceil(len(y)/self.args.batch_size)))):
                ids=torch.as_tensor(idx,device=self.device)
                logits=self.model(x[ids]); k=logits.shape[1]
                targets=yt[ids,None].expand(-1,k).reshape(-1)
                # Mean weighted loss over ensemble members, with class weights fixed from training.
                loss=torch.nn.functional.cross_entropy(logits.reshape(-1,2),targets,weight=weights,reduction='none').mean()
                if not torch.isfinite(loss): raise ValueError('Nonfinite TabM training loss')
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if validation is not None and epoch in checkpoints:
                self.model.eval()
                vx, vy = validation
                prob = self.predict_proba(vx)[:,1]
                self.validation_scores.append((epoch, metrics(vy,prob,(prob>=self.args.probability_threshold).astype(int))))
                self.model.train()
        self.model.eval()
        return self
    def predict_proba(self,X):
        import torch
        x=np.asarray(X).astype('float32')
        out=[]
        with torch.inference_mode():
            for i in range(0,len(x),4096):
                logits=self.model(torch.as_tensor(x[i:i+4096],device=self.device))
                out.append(logits.softmax(-1).mean(1).cpu().numpy())
        return np.concatenate(out,axis=0)


# Exact population-feature functions from the existing healthy feature extractor.
GROUP=['subject','file','leg','stance_id']
EPS=1e-12
TEMPLATE_BINS=[(-300,-250),(-250,-200),(-200,-150),(-150,-100)]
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





def resolve_device(device):
    import torch
    if device == 'auto': return 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available(): raise ValueError('CUDA unavailable')
    return device


def build_edl(n_features, hidden, dropout):
    from torch import nn
    layers=[]; n=n_features
    for width in hidden:
        layers.extend([nn.Linear(n,width),nn.BatchNorm1d(width),nn.ReLU(),nn.Dropout(dropout)])
        n=width
    return nn.Sequential(*layers,nn.Linear(n,2),nn.Softplus())


def edl_loss(alpha, y, kl_weight):
    import torch
    target=torch.nn.functional.one_hot(y,2).to(alpha.dtype)
    # Type-II maximum likelihood: -log of the Dirichlet mean for true class.
    nll=(target*(alpha.sum(1,keepdim=True).log()-alpha.log())).sum(1)
    a=target+(1-target)*alpha
    total=a.sum(1,keepdim=True)
    kl=(torch.lgamma(total).squeeze(1)-torch.lgamma(a).sum(1)
        -torch.lgamma(alpha.new_tensor(2.0))
        +((a-1)*(torch.digamma(a)-torch.digamma(total))).sum(1))
    return (nll+kl_weight*kl).mean()


class EDLClassifier:
    def __init__(self,args): self.args=args
    def fit(self,X,y):
        import torch
        torch.manual_seed(SEED)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
        self.device=torch.device(resolve_device(self.args.device)); self.classes_=np.array([0,1])
        self.architecture=dict(n_features=X.shape[1],hidden=[256,128,64],dropout=.3)
        self.model=build_edl(**self.architecture).to(self.device)
        x=torch.as_tensor(X,dtype=torch.float32,device=self.device)
        yt=torch.as_tensor(y,dtype=torch.long,device=self.device)
        opt=torch.optim.Adam(self.model.parameters(),lr=.001,weight_decay=.0001)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=self.args.edl_epochs)
        rng=np.random.default_rng(SEED)
        for ep in range(1,self.args.edl_epochs+1):
            self.model.train(); order=rng.permutation(len(y))
            chunks=[order[i:i+256] for i in range(0,len(order),256)]
            if len(chunks[-1])==1:
                if len(chunks)==1: raise ValueError('EDL needs at least two samples')
                chunks[-2]=np.r_[chunks[-2],chunks[-1]]; chunks.pop()
            for idx in chunks:
                ix=torch.as_tensor(idx,device=self.device)
                loss=edl_loss(self.model(x[ix])+1,yt[ix],self.args.edl_kl*min(1.,ep/(.3*self.args.edl_epochs)))
                if not torch.isfinite(loss): raise ValueError('Nonfinite EDL loss')
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            sched.step()
        self.model.eval(); return self
    def predict_proba_uncertainty(self,X):
        import torch
        p=[]; u=[]
        with torch.inference_mode():
            for x in np.array_split(np.asarray(X,dtype=np.float32),max(1,int(np.ceil(len(X)/4096)))):
                a=self.model(torch.as_tensor(x,device=self.device))+1
                total=a.sum(1,keepdim=True); p.append((a/total).cpu().numpy()); u.append((2/total[:,0]).cpu().numpy())
        return np.concatenate(p),np.concatenate(u)
    def predict_proba(self,X): return self.predict_proba_uncertainty(X)[0]


class TabPackPredictorWrapper:
    # The official predictor, not the training estimator or its temporary checkpoints.
    def __init__(self,predictor,device='cuda'):
        import torch
        self.device=torch.device(resolve_device(device)); self.classes_=np.array([0,1])
        self.model=predictor.to(self.device).eval()
    def predict_proba(self,X):
        import torch
        result=[]
        with torch.inference_mode():
            for i in range(0,len(X),4096):
                x=torch.as_tensor(np.asarray(X[i:i+4096],dtype=np.float32),device=self.device)
                _, ensembles=self.model(x,None)
                result.append(ensembles['greedy'].cpu().numpy())
        return np.concatenate(result)


def make_tabpack(args):
    from tabpackage.sklearn import TabPackClassifier, GreedyEnsemble, IntUniformDistribution, LogUniformDistribution, OptionalDistribution, UniformDistribution
    # Compact variant of ICML 2026 plain TabPack (no embeddings), F.3 sampling ranges.
    return TabPackClassifier(n_models=args.tabpack_candidates,n_blocks=IntUniformDistribution(1,4),
        d_block=args.tabpack_width,dropout=OptionalDistribution(UniformDistribution(0.,.5)),
        numerical_embeddings='none',optimizer='muon-adamw',adamw_lr=LogUniformDistribution(.0001,.005),
        muon_lr=LogUniformDistribution(.001,.1),weight_decay=LogUniformDistribution(.001,1.),
        batch_size=256,max_epochs=args.tabpack_epochs,early_stopping_patience=16,
        eval_criterion_metric='roc_auc',ensemble_eval_criterion_metric='roc_auc',
        ensembles={'greedy':GreedyEnsemble(max_ensemble_size=args.tabpack_members,algorithm_metric='roc_auc',early_stopping_patience=32)},
        prediction_ensemble='greedy',random_state=SEED,device=resolve_device(args.device),
        max_pack_size=min(args.tabpack_candidates,args.tabpack_parallel),print_progress=False)


def select_inner_subjects(d,fraction):
    # Subject-level split only. Try deterministic permutations until both sets have both labels.
    subjects=np.array(sorted(d.subject.unique())); n=max(1,int(round(len(subjects)*fraction)))
    n=min(n,len(subjects)-2)
    if n<1: raise ValueError('TabPack requires >=3 training subjects')
    rng=np.random.default_rng(SEED)
    for _ in range(100):
        val=set(rng.permutation(subjects)[:n]); mask=d.subject.isin(val)
        if set(d.loc[mask,'label'])>={0,1} and set(d.loc[~mask,'label'])>={0,1}: return val
    raise ValueError('No valid grouped TabPack inner split')


def fit_tabpack(args, outer_data, full_x, full_y, base, cfg, tag, audit):
    subjects=set(outer_data.subject); val=select_inner_subjects(outer_data,args.tabpack_val_fraction)
    d=base[base.subject.isin(subjects)].copy(); mask=d.subject.isin(val)
    if set(d.subject)!=subjects or len(d)!=len(outer_data): raise ValueError('Base feature membership mismatch')
    if set(map(tuple,d[META[:7]].to_numpy())) != set(map(tuple,outer_data[META[:7]].to_numpy())):
        # CSV round-trip may differ by a last-bit time; compare stable stance/grid/label identity instead.
        keys=['subject','stance_id','file','leg','t_rel_hr_ms','label']
        if set(map(tuple,d[keys].to_numpy()))!=set(map(tuple,outer_data[keys].to_numpy())): raise ValueError('Base feature rows mismatch')
    # Recompute supervised population features using ONLY inner-training subjects.
    a,b,_=population_features(d.loc[~mask],d.loc[mask],cfg['nkpr_lag_ms']//10,cfg['ridge'],cfg['slope_history'],cfg['crossfit_folds'],cfg['seed'])
    a,b=binary(a),binary(b); x,params,_=fit_pipeline(a,args.pca_components); vx=apply_pipeline(b,params)
    model=make_tabpack(args)
    model.fit(x.astype('float32'),a.label.to_numpy('int64'),extra_set=(vx.astype('float32'),b.label.to_numpy('int64')))
    # Official refit: selected hyperparameters and epochs, all outer-training subjects.
    model.refit(full_x.astype('float32'),full_y.astype('int64'),ensemble='greedy')
    if not np.array_equal(model.classes_,[0,1]): raise ValueError('Unexpected TabPack classes')
    # The released sklearn estimator materializes the official deployment predictor here.
    predictor=model._predictor
    if predictor is None: raise RuntimeError('TabPackage API changed: missing fitted predictor')
    wrapped=TabPackPredictorWrapper(predictor,resolve_device(args.device))
    audit.append(dict(fold=tag,fit_subjects=sorted(subjects-val),selection_subjects=sorted(val),refit_subjects=sorted(subjects)))
    return wrapped


def benchmark_cpu(model,X,args):
    from threadpoolctl import threadpool_limits
    import platform
    # Cached model, CPU, batch size 1, warm-up excluded. No feature extraction/IO.
    x=np.asarray(X[:min(len(X),32)],dtype=float)
    if hasattr(model,'n_threads'): model.n_threads=1
    if hasattr(model,'n_threads_'): model.n_threads_=1
    if hasattr(model,'n_jobs'): model.n_jobs=1
    with threadpool_limits(limits=1):
        for i in range(20): model.predict_proba(x[i%len(x):i%len(x)+1])
        ts=[]
        for i in range(args.latency_repeats):
            a=x[i%len(x):i%len(x)+1]; start=time.perf_counter_ns(); model.predict_proba(a); ts.append((time.perf_counter_ns()-start)/1e6)
    return dict(mean_ms=float(np.mean(ts)),median_ms=float(np.median(ts)),p95_ms=float(np.percentile(ts,95)),max_ms=float(np.max(ts)),repeats=len(ts),batch_size=1,cpu_threads=1,cpu=platform.processor() or platform.machine())


def make_model(name,args):
    if name=='LDA': return LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto',priors=[.5,.5])
    if name=='RBF-SVM': return SVC(kernel='rbf',C=1.0,gamma='scale',probability=True,class_weight='balanced',random_state=SEED)
    if name=='LogisticRegression': return LogisticRegression(penalty='l2',C=1.0,solver='lbfgs',max_iter=2000,class_weight='balanced',random_state=SEED)
    if name=='LightGBM':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(objective='binary',n_estimators=250,learning_rate=.05,max_depth=4,num_leaves=15,min_child_samples=args.min_child_samples,subsample=.8,subsample_freq=1,colsample_bytree=.8,class_weight='balanced',reg_alpha=.1,reg_lambda=1.,random_state=SEED,n_jobs=args.jobs,verbosity=-1)
    if name=='TabM': return TabMClassifier(args)
    if name=='EDL-MLP': return EDLClassifier(args)
    if name=='RealMLP-TD-S':
        from pytabkit import RealMLP_TD_S_Classifier
        # Paper TD-S classification defaults, no inner validation: fixed full 256 epochs.
        # CPU fit ensures portable joblib artifact; library applies its own robust preprocessing.
        return RealMLP_TD_S_Classifier(device='cuda',random_state=SEED,n_threads=args.jobs,n_cv=1,n_refit=0,val_fraction=0.,n_epochs=args.realmlp_epochs,stop_epoch=args.realmlp_epochs,num_emb_type='none',use_parametric_act=False,hidden_sizes=[256,256,256],batch_size=256,predict_batch_size=1024,act='selu',lr=.04,p_drop=0.,wd=0.,use_ls=True,ls_eps=.1,n_ens=1,verbosity=0)
    raise KeyError(name)


# Persist classifiers without pickling custom __main__ classes.
def save_classifier(model, name, dest, args, n_features):
    dest.mkdir(parents=True, exist_ok=True)
    if name == 'TabM':
        import torch
        path = dest / 'TabM.pt'
        payload = dict(state_dict={k: v.detach().cpu() for k, v in model.model.state_dict().items()},
                       architecture=dict(n_num_features=int(n_features), d_out=2,
                                         k=args.tabm_k, n_blocks=2, d_block=64, dropout=0.1),
                       classes=[int(c) for c in model.classes_])
        tmp = path.with_suffix('.tmp')
        torch.save(payload, tmp)
    elif name=='EDL-MLP':
        import torch
        path=dest/(name+'.pt'); tmp=path.with_suffix('.tmp')
        torch.save(dict(kind=name,architecture=model.architecture,classes=[0,1],state_dict={k:v.detach().cpu() for k,v in model.model.state_dict().items()}),tmp)
    elif name=='TabPack':
        import torch, copy
        path=dest/(name+'.pt'); tmp=path.with_suffix('.tmp')
        # Official predictor export includes library-defined modules; trusted loads only.
        torch.save(dict(kind=name,classes=[0,1],predictor=copy.deepcopy(model.model).cpu().eval()),tmp)
    else:
        path = dest / (name + '.joblib')
        tmp = path.with_suffix('.tmp')
        joblib.dump(model, tmp, compress=3)
    tmp.replace(path)
    return path


def load_classifier(path, device='cuda'):
    """Load only trusted artifacts, with matching library versions."""
    path = Path(path)
    if path.suffix == '.joblib':
        return joblib.load(path)
    if path.suffix != '.pt':
        raise ValueError(f'Unknown model format: {path}')
    import torch
    if path.stem=='TabPack':
        ckpt=torch.load(path,map_location='cpu',weights_only=False)
        if ckpt['kind']!='TabPack': raise ValueError('Invalid TabPack checkpoint')
        return TabPackPredictorWrapper(ckpt['predictor'],device)
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if ckpt.get('kind')=='EDL-MLP':
        wrapper=EDLClassifier(None); wrapper.device=torch.device(resolve_device(device)); wrapper.classes_=np.asarray(ckpt['classes']); wrapper.architecture=ckpt['architecture']
        wrapper.model=build_edl(**wrapper.architecture); wrapper.model.load_state_dict(ckpt['state_dict'],strict=True); wrapper.model.to(wrapper.device).eval(); return wrapper
    from tabm import TabM
    wrapper = TabMClassifier(None)
    wrapper.device = torch.device(resolve_device(device))
    wrapper.classes_ = np.asarray(ckpt['classes'], dtype=int)
    wrapper.model = TabM.make(**ckpt['architecture'])
    wrapper.model.load_state_dict(ckpt['state_dict'], strict=True)
    wrapper.model.to(wrapper.device).eval()
    return wrapper


def transform_saved_features(X, fold_dir):
    """Transform already-extracted 24 features using the frozen outer-fold fit."""
    params = json.loads((Path(fold_dir)/'transform_parameters.json').read_text())
    if isinstance(X, pd.DataFrame):
        X = X.loc[:, params['features']].to_numpy(float)
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(params['features']):
        raise ValueError('Expected a matrix of 24 features in saved feature order')
    X = np.where(np.isfinite(X), X, np.asarray(params['median']))
    X = (X - np.asarray(params['scaler_mean'])) / np.asarray(params['scaler_scale'])
    if params['pca_components'] is not None:
        X = (X - np.asarray(params['pca_mean'])) @ np.asarray(params['pca_components']).T
    return X


def predict_saved(X, fold_dir, model_name, device='cuda'):
    """Convenience loader for batch inference; cache model/params for real-time use."""
    fold_dir = Path(fold_dir)
    manifest = json.loads((fold_dir/'model_manifest.json').read_text())
    entry = manifest['models'][model_name]
    model = load_classifier(fold_dir/entry['path'], device=device)
    z = transform_saved_features(X, fold_dir)
    p = np.asarray(model.predict_proba(z)[:, list(model.classes_).index(1)], float)
    return p, (p >= manifest['probability_threshold']).astype(int)

def load_data(path,split):
    d=pd.read_csv(path,dtype={'subject':str,'stance_id':str})
    missing=set(META+FEATURES)-set(d.columns)
    if missing: raise ValueError(f'{path}: missing {missing}')
    if d.empty or d[META].isna().any().any(): raise ValueError(f'{path}: missing metadata')
    if not d.split.eq(split).all() or not d.label.isin([-1,0,1]).all(): raise ValueError(f'{path}: invalid split/label')
    if not np.isfinite(d[['t','t_rel_hr_ms','session']].to_numpy(float)).all(): raise ValueError('Invalid times/session')
    if not d.session.isin([1,2,3]).all(): raise ValueError('Invalid session')
    if d.duplicated(['stance_id','t']).any(): raise ValueError('Duplicate stance/time')
    if (d.groupby('stance_id')[['subject','session','file','leg']].nunique()>1).any().any(): raise ValueError('Inconsistent stance metadata')
    # Enforce complete HR-aligned stances and exact label boundaries.
    grid=np.arange(-NEGATIVE_START_MS,0,EXPECTED_STEP_MS)
    expected=np.where(grid>=-LATE_BOUND_MS,-1,(grid>=-EARLY_BOUND_MS).astype(int))
    for sid,g in d.groupby('stance_id',sort=False):
        g=g.sort_values('t')
        if not 20<=len(g)<=30 or not np.allclose(g.t_rel_hr_ms,grid[-len(g):],atol=1e-5,rtol=0) or not np.array_equal(g.label.to_numpy(),expected[-len(g):]):
            raise ValueError(f'{path}: incomplete or incorrectly labeled stance {sid}')
        if not np.allclose(np.diff(g.t)*1000,EXPECTED_STEP_MS,atol=1e-4,rtol=0):
            raise ValueError(f'{path}: incorrect step in stance {sid}')
    d[FEATURES]=d[FEATURES].apply(pd.to_numeric,errors='raise').replace([np.inf,-np.inf],np.nan)
    return d

METRICS=['accuracy','bacc','f1','macro_f1','precision','recall','specificity','roc_auc','pr_auc']

def metrics(y,p,pred):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    both=len(np.unique(y))==2
    return dict(n_test=len(y),n_positive=int(y.sum()),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),
        accuracy=accuracy_score(y,pred),bacc=balanced_accuracy_score(y,pred) if both else np.nan,
        f1=f1_score(y,pred,zero_division=0),macro_f1=f1_score(y,pred,labels=[0,1],average='macro',zero_division=0),precision=precision_score(y,pred,zero_division=0),
        recall=recall_score(y,pred,zero_division=0) if tp+fn else np.nan,
        specificity=tn/(tn+fp) if tn+fp else np.nan,
        roc_auc=roc_auc_score(y,p) if both else np.nan,pr_auc=average_precision_score(y,p) if both else np.nan)

def summarize(df):
    g=df.groupby(['model','n_components'])[METRICS].agg(['mean','std','count'])
    g.columns=['_'.join(c) for c in g.columns]
    return g.reset_index()


def write_json(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')

def fit_pipeline(d,k):
    imp=TrainMedian().fit(d[FEATURES]); x=imp.transform(d[FEATURES])
    scaler=StandardScaler().fit(x); x=scaler.transform(x)
    pca=None
    if k:
        if k>min(x.shape): raise ValueError('PCA dimension exceeds training data')
        pca=PCA(n_components=k,svd_solver='full',whiten=False).fit(x)
        if not np.isfinite(pca.explained_variance_ratio_).all(): raise ValueError('Invalid PCA variance')
        x=pca.transform(x)
    params=dict(features=FEATURES,median=imp.median.tolist(),scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),pca_components=pca.components_.tolist() if k else None,pca_mean=pca.mean_.tolist() if k else None)
    return x,params,pca

def apply_pipeline(d,params):
    x=d[FEATURES].to_numpy(float)
    x=np.where(np.isfinite(x),x,np.asarray(params['median']))
    x=(x-np.asarray(params['scaler_mean']))/np.asarray(params['scaler_scale'])
    if params['pca_components'] is not None:
        x=(x-np.asarray(params['pca_mean']))@np.asarray(params['pca_components']).T
    return x

def binary(d):
    return d.loc[d.label.isin([0,1])].copy()

def check_population(path,subjects):
    obj=json.loads(path.read_text())
    if set(obj['fit_subjects'])!=set(subjects): raise ValueError(f'{path}: incorrect fitting membership')
    seen=[]
    for a in obj['crossfit']:
        fit=set(a['fit_subjects']); held=set(a['transform_subjects'])
        if fit & held or fit|held!=set(subjects): raise ValueError(f'{path}: cross-fit leakage')
        seen.extend(held)
    if sorted(seen)!=sorted(subjects): raise ValueError(f'{path}: invalid cross-fit coverage')
    return obj

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('healthy_features_full24_z30'))
    ap.add_argument('--out',type=Path,default=Path('healthy_final_models_z30_all24_8models'))
    ap.add_argument('--pca-components',type=int,default=0)
    ap.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
    ap.add_argument('--expected-subjects',type=int,default=60)
    ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    ap.add_argument('--epochs',type=int,default=100)
    ap.add_argument('--epoch-candidates',type=int,nargs='+',default=[100],help='TabM validation checkpoints; selected by mean patient-level BAcc')
    ap.add_argument('--batch-size',type=int,default=128)
    ap.add_argument('--tabm-k',type=int,default=16)
    ap.add_argument('--min-child-samples',type=int,default=5)
    ap.add_argument('--jobs',type=int,default=4)
    ap.add_argument('--probability-threshold',type=float,default=.5)
    ap.add_argument('--tabpack-candidates',type=int,default=32)
    ap.add_argument('--tabpack-members',type=int,default=8)
    ap.add_argument('--tabpack-width',type=int,default=128)
    ap.add_argument('--tabpack-parallel',type=int,default=16)
    ap.add_argument('--tabpack-epochs',type=int,default=100)
    ap.add_argument('--tabpack-val-fraction',type=float,default=.2)
    ap.add_argument('--realmlp-epochs',type=int,default=256)
    ap.add_argument('--edl-epochs',type=int,default=25)
    ap.add_argument('--edl-kl',type=float,default=.01)
    ap.add_argument('--latency-repeats',type=int,default=200)
    args=ap.parse_args(); models=list(dict.fromkeys(args.models)); k=args.pca_components
    candidates=sorted(set(args.epoch_candidates))
    if not 0<=k<=24 or not 0<=args.probability_threshold<=1 or min(args.jobs,args.epochs,args.batch_size,args.tabm_k,args.min_child_samples,args.expected_subjects)<1 or min(candidates)<1 or max(candidates)>args.epochs: ap.error('Invalid settings; epoch candidates must be within epochs')
    if min(args.tabpack_candidates,args.tabpack_members,args.tabpack_width,args.tabpack_parallel,args.tabpack_epochs,args.realmlp_epochs,args.edl_epochs,args.latency_repeats)<1 or args.tabpack_members>args.tabpack_candidates or not 0<args.tabpack_val_fraction<1 or not np.isfinite(args.edl_kl) or args.edl_kl<0: ap.error('Invalid new model settings')
    root,out=args.root.resolve(),args.out.resolve()
    if out.exists() and any(out.iterdir()): ap.error('Output not empty')
    cfg=json.loads((root/'feature_config.json').read_text()); full=root/'full'
    if cfg['feature_columns']!=FEATURES or cfg['window_ms']!=100 or cfg['step_ms']!=10: ap.error('Feature config mismatch')
    if json.loads((full/'feature_config.json').read_text())!=cfg: ap.error('Full feature config mismatch')
    completion=json.loads((root/'completion.json').read_text())
    subjects=sorted(completion['subjects'])
    if completion['mode']!='both' or len(set(subjects))!=args.expected_subjects or len(subjects)!=args.expected_subjects: ap.error('Require complete both-mode feature extraction')
    folders=sorted(f for f in (root/'folds').glob('fold_*') if f.is_dir())
    infos=[json.loads((f/'fold_info.json').read_text()) for f in folders]
    held=[i['held_out_subject'] for i in infos]
    if sorted(held)!=subjects or any(set(i['train_subjects'])!=set(subjects)-{h} or i['validation_subjects']!=[h] for i,h in zip(infos,held)): ap.error('Incomplete LOSO membership')
    if set(json.loads((full/'training_info.json').read_text())['train_subjects'])!=set(subjects): ap.error('Full training membership mismatch')
    check_population(full/'population_parameters.json',subjects)
    if set(models)&TORCH_MODELS:
        import torch
        torch.set_num_threads(args.jobs)
        if args.device=='cuda' and not torch.cuda.is_available() and set(models)&{'TabM','TabPack','EDL-MLP'}: ap.error('CUDA unavailable')
    if 'TabM' in models: import tabm
    if 'TabPack' in models:
        import tabpackage
        base=pd.read_csv(root/'base_features.csv',dtype={'subject':str,'stance_id':str})
        if set(base.subject)!=set(subjects) or len(base)!=completion['n_windows'] or base.duplicated(['stance_id','t']).any(): ap.error('Invalid base features for nested TabPack')
    else: base=None
    if 'RealMLP-TD-S' in models: import pytabkit
    if 'LightGBM' in models: import lightgbm
    out.mkdir(parents=True,exist_ok=True)
    settings=dict(vars(args)); settings.update(root=str(root),out=str(out),seed=SEED,features=FEATURES,protocol='LOSO validation then full healthy refit',versions={p:version(p) for p in ['numpy','pandas','scikit-learn','joblib']+(['lightgbm'] if 'LightGBM' in models else [])+(['torch'] if set(models)&TORCH_MODELS else [])+(['tabm'] if 'TabM' in models else [])+(['tabpackage'] if 'TabPack' in models else [])+(['pytabkit'] if 'RealMLP-TD-S' in models else [])})
    settings['new_model_protocol']={'TabPack':'official plain compact; nested subject split and population crossfit; ROC AUC selection; full refit','RealMLP-TD-S':'official fixed epochs, CPU, single network, native robust transforms, no validation split','EDL-MLP':'EMG paper backbone, type-II NLL + annealed KL; no uncertainty rejection'}
    write_json(out/'run_settings.json',settings)
    rows=[]; epoch_rows=[]; predictions=[]; tabpack_audit=[]; latencies=[]
    try:
        for folder,h,info in zip(folders,held,infos):
            check_population(folder/'population_parameters.json',info['train_subjects'])
            tr=load_data(folder/'train_features.csv','train'); va=load_data(folder/'validation_features.csv','validation')
            if set(tr.subject)!=set(subjects)-{h} or set(va.subject)!={h} or set(tr.stance_id)&set(va.stance_id): raise ValueError(f'{folder}: leakage or wrong membership')
            a,b=binary(tr),binary(va); y=a.label.to_numpy(int); yt=b.label.to_numpy(int)
            if set(y)!={0,1} or not len(yt): raise ValueError(f'{folder}: insufficient classes')
            ax,params,_=fit_pipeline(a,k); bx=apply_pipeline(b,params)
            for name in models:
                if name=='TabPack':
                    model=fit_tabpack(args,tr,ax,y,base,cfg,folder.name,tabpack_audit)
                else: model=make_model(name,args)
                if name=='TabM':
                    model.fit(ax,y,validation=(bx,yt),checkpoints=candidates)
                    for ep,m in model.validation_scores: epoch_rows.append(dict(fold=folder.name,subject=h,epoch=ep,**m))
                elif name!='TabPack': model.fit(ax,y)
                p=np.asarray(model.predict_proba(bx)[:,list(model.classes_).index(1)],float)
                if not np.isfinite(p).all() or np.any((p<0)|(p>1)): raise ValueError('Invalid probability')
                pred=(p>=args.probability_threshold).astype(int)
                rows.append(dict(fold=folder.name,subject=h,model=name,n_components=k,n_train=len(y),**metrics(yt,p,pred)))
                pr=b[META].assign(fold=folder.name,model=name,probability=p,predicted=pred)
                if name=='EDL-MLP': pr['vacuity']=model.predict_proba_uncertainty(bx)[1]
                predictions.append(pr)
                del model
            print(f'{folder.name}: {h}, {len(y)} train / {len(yt)} validation binary windows',flush=True)
            pd.DataFrame(rows).to_csv(out/'validation_subject_metrics.csv',index=False)
            if epoch_rows: pd.DataFrame(epoch_rows).to_csv(out/'tabm_epoch_subject_metrics.csv',index=False)
        df=pd.DataFrame(rows); summarize(df).to_csv(out/'validation_summary.csv',index=False)
        pd.concat(predictions,ignore_index=True).to_csv(out/'validation_predictions.csv',index=False)
        selected=args.epochs
        if 'TabM' in models:
            e=pd.DataFrame(epoch_rows); agg=e.groupby('epoch').bacc.agg(['mean','std','count']).reset_index()
            if not agg['count'].gt(0).all() or agg['count'].nunique()!=1: raise ValueError('No comparable valid TabM epoch metrics')
            agg=agg.sort_values(['mean','epoch'],ascending=[False,True]); selected=int(agg.iloc[0].epoch)
            agg.to_csv(out/'tabm_epoch_selection.csv',index=False)
        write_json(out/'selected_settings.json',dict(tabm_epochs=selected if 'TabM' in models else None,pca_components=k,selection='maximum mean subject-level BAcc; tie smaller epoch; single-class BAcc excluded',validation_metrics_epoch=args.epochs,models=models))
        args.epochs=selected
        tr=load_data(full/'train_features.csv','train')
        if set(tr.subject)!=set(subjects) or len(tr)!=completion['n_windows']: raise ValueError('Full training table mismatch')
        a=binary(tr); y=a.label.to_numpy(int)
        if set(y)!={0,1}: raise ValueError('Full training lacks binary class')
        ax,params,pca=fit_pipeline(a,k)
        for f in ('population_parameters.json','feature_config.json','training_info.json'): shutil.copy2(full/f,out/f)
        write_json(out/'transform_parameters.json',params)
        if pca is not None:
            pd.DataFrame(dict(component=np.arange(1,k+1),explained_variance_ratio=pca.explained_variance_ratio_,cumulative_variance_ratio=np.cumsum(pca.explained_variance_ratio_))).to_csv(out/'pca_explained_variance.csv',index=False)
            pd.DataFrame(pca.components_,columns=FEATURES).assign(component=np.arange(1,k+1)).to_csv(out/'pca_component_coefficients.csv',index=False)
        manifest=dict(train_subjects=subjects,n_components=k,n_classifier_features=ax.shape[1],probability_threshold=args.probability_threshold,models={},tabm_epochs=selected if 'TabM' in models else None,complete=False)
        write_json(out/'model_manifest.json',manifest)
        for name in models:
            print(f'Full training: {name}',flush=True)
            model=fit_tabpack(args,tr,ax,y,base,cfg,'full',tabpack_audit) if name=='TabPack' else make_model(name,args).fit(ax,y)
            check=a[FEATURES].iloc[:min(32,len(a))]; original=model.predict_proba(ax[:len(check)])[:,list(model.classes_).index(1)]
            path=save_classifier(model,name,out/'models',args,ax.shape[1])
            try:
                restored=load_classifier(path,device='cuda'); z=transform_saved_features(check,out)
                p=restored.predict_proba(z)[:,list(restored.classes_).index(1)]
                err=float(np.max(np.abs(p-original)))
                if not np.allclose(p,original,rtol=1e-5,atol=1e-6): raise ValueError(f'Reload mismatch {err}')
            except Exception:
                path.unlink(missing_ok=True); raise
            manifest['models'][name]=dict(path=path.relative_to(out).as_posix(),format=path.suffix[1:],reload_max_abs_error=err,verified_windows=len(check))
            write_json(out/'model_manifest.json',manifest)
            if set(models)&TORCH_MODELS:
                import torch
                prior_threads=torch.get_num_threads(); torch.set_num_threads(1)
            try: latencies.append(dict(model=name,artifact_bytes=path.stat().st_size,**benchmark_cpu(restored,z,args)))
            finally:
                if set(models)&TORCH_MODELS: torch.set_num_threads(prior_threads)
            pd.DataFrame(latencies).to_csv(out/'inference_latency_cpu.csv',index=False)
            del model,restored
        if tabpack_audit: write_json(out/'tabpack_inner_splits.json',tabpack_audit)
        manifest['complete']=True; write_json(out/'model_manifest.json',manifest)
        print(f'Complete: {len(models)} final models, {len(subjects)} healthy subjects',flush=True)
    except Exception as exc:
        write_json(out/'failure.json',dict(error=repr(exc)))
        raise

if __name__=='__main__': main()
