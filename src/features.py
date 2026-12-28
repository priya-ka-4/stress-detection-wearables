"""Extract windowed features from WESAD subject pickles.
Binary task: stress (label 2) vs non-stress (baseline 1 + amusement 3)."""
import pickle, sys, os, numpy as np, pandas as pd
from scipy.signal import find_peaks, butter, sosfiltfilt

class SafeUnpickler(pickle.Unpickler):
    ALLOWED = {('numpy.core.multiarray','_reconstruct'),('numpy._core.multiarray','_reconstruct'),
               ('numpy','ndarray'),('numpy','dtype'),('numpy.core.multiarray','scalar'),('numpy._core.multiarray','scalar')}
    def find_class(self, mod, name):
        if (mod, name) in self.ALLOWED:
            import importlib; return getattr(importlib.import_module(mod), name)
        raise pickle.UnpicklingError(f'blocked {mod}.{name}')

FS = {'chest':700, 'ACC':32, 'BVP':64, 'EDA':4, 'TEMP':4}
WIN, STEP = 60, 30  # seconds

def bp(x, lo, hi, fs, order=3):
    sos = butter(order, [lo/(fs/2), hi/(fs/2)], 'band', output='sos'); return sosfiltfilt(sos, x)

def stats(p, x):
    return {p+'_mean':np.mean(x), p+'_std':np.std(x), p+'_min':np.min(x), p+'_max':np.max(x),
            p+'_slope':np.polyfit(np.arange(len(x)), x, 1)[0]*len(x)}

def hr_feats(p, sig, fs, dist_s=0.33):
    pk, _ = find_peaks(sig, distance=int(dist_s*fs), prominence=np.std(sig)*0.5)
    rr = np.diff(pk)/fs
    rr = rr[(rr>0.3)&(rr<1.6)]
    if len(rr) < 5: return {p+k:np.nan for k in ['_hr','_hr_std','_rmssd','_sdnn','_pnn50']}
    return {p+'_hr':60/rr.mean(), p+'_hr_std':np.std(60/rr), p+'_rmssd':np.sqrt(np.mean(np.diff(rr)**2)),
            p+'_sdnn':np.std(rr), p+'_pnn50':np.mean(np.abs(np.diff(rr))>0.05)}

def scr_count(eda, fs):
    pk, _ = find_peaks(eda, prominence=0.01, distance=int(fs)); return len(pk)

def resp_rate(r, fs):
    pk, _ = find_peaks(r, distance=int(1.5*fs), prominence=np.std(r)*0.3); return len(pk)*60/(len(r)/fs)

def subject_features(path):
    with open(path,'rb') as f: d = SafeUnpickler(f, encoding='latin1').load()
    subj = os.path.basename(path).split('.')[0]
    c, w, lab = d['signal']['chest'], d['signal']['wrist'], d['label'].ravel()
    fc = FS['chest']
    ecg = bp(c['ECG'].ravel(), 5, 15, fc)
    resp = bp(c['Resp'].ravel()[::70], 0.1, 0.5, 10)  # 10 Hz
    bvp = bp(w['BVP'].ravel(), 0.7, 3.5, 64)
    rows = []
    n = len(lab)
    for s in range(0, n - WIN*fc, STEP*fc):
        e = s + WIN*fc
        l = lab[s:e]
        vals, cnt = np.unique(l, return_counts=True)
        maj = vals[cnt.argmax()]
        if maj not in (1,2,3) or cnt.max() < 0.9*len(l): continue
        t0, t1 = s/fc, e/fc
        r = {'subject':subj, 'label':int(maj==2), 'condition':int(maj)}
        # chest
        r.update(hr_feats('c_ecg', ecg[s:e], fc))
        eda = c['EDA'].ravel()[s:e][::70]  # 10 Hz
        r.update(stats('c_eda', eda)); r['c_eda_scr'] = scr_count(eda, 10)
        r.update(stats('c_temp', c['Temp'].ravel()[s:e][::70]))
        rr = resp[s//70:e//70]; r['c_resp_rate'] = resp_rate(rr, 10); r['c_resp_std'] = np.std(rr)
        r['c_emg_std'] = np.std(c['EMG'].ravel()[s:e])
        acc = np.linalg.norm(c['ACC'][s:e:70], axis=1); r.update({'c_acc_mean':acc.mean(), 'c_acc_std':acc.std()})
        # wrist
        def ws(key): fs=FS[key]; return w[key][int(t0*fs):int(t1*fs)]
        r.update(hr_feats('w_bvp', bvp[int(t0*64):int(t1*64)], 64))
        weda = ws('EDA').ravel(); r.update(stats('w_eda', weda)); r['w_eda_scr'] = scr_count(weda, 4)
        r.update(stats('w_temp', ws('TEMP').ravel()))
        wacc = np.linalg.norm(ws('ACC'), axis=1); r.update({'w_acc_mean':wacc.mean(), 'w_acc_std':wacc.std()})
        rows.append(r)
    return pd.DataFrame(rows)

if __name__ == '__main__':
    root, out = sys.argv[1], sys.argv[2]
    subs = sorted([s for s in os.listdir(root) if s.startswith('S')], key=lambda x:int(x[1:]))
    dfs = []
    for s in subs:
        p = os.path.join(root, s, s+'.pkl')
        if os.path.exists(p):
            df = subject_features(p); print(s, len(df), df.label.mean().round(2), flush=True); dfs.append(df)
    pd.concat(dfs).to_csv(out, index=False)
