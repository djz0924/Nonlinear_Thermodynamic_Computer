#!/usr/bin/env python3
"""P1-D/P1-E reproducible figures from EXISTING server CSVs (no GPU runs).
Usage: python build_p1d_figures.py --root results/physica_a_supplement --out results/physica_a_supplement/submission_figures
Required: numpy pandas scipy matplotlib.  No sample values are embedded.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# EPS/PDF vector artwork: keep editable paths and embedded TrueType outlines.
plt.rcParams.update({'ps.fonttype': 42, 'pdf.fonttype': 42,
                     'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.titlesize': 10, 'axes.labelsize': 9,
                     'legend.fontsize': 8})
from matplotlib.ticker import ScalarFormatter

M = 512
SEEDS = [20261019, 20261020, 20261021, 20261022, 20261023]
TF_REPLICATED = [0.1, 0.6, 1.0]
TF_SCAN = [0.1, 0.3, 0.6, 1.0]
J4_SCAN = [0., 0.25, 0.5, 1.0]
KEYS = ['index','reservoir','condition','neuron']


def check_file(p, consumed):
    if not p.is_file():
        raise FileNotFoundError(f'Missing required server artifact: {p}')
    consumed.add(p.resolve())
    return p


def path_for(root, tf, seed, j4):
    if seed == 20261019:
        if tf == 1.0 and j4 in (0., 1.):
            return root/'p1c_full'/f'J4_{j4}_noclip'
        return root/'p1d_scan'/f'tf_{tf}_J4_{j4}'
    if tf == 1.0:
        return root/'p1c_seed_full'/f'seed_{seed}_J4_{j4}'
    return root/'p1d_seed_confirm'/f'tf_{tf}_seed_{seed}_J4_{j4}'


def read_one(root, tf, seed, j4, consumed):
    folder=path_for(root,tf,seed,j4)
    path=check_file(folder/'moment_diagnostics.csv',consumed)
    cp=check_file(folder/'clipping_diagnostics.csv',consumed)
    c=pd.read_csv(cp)
    assert len(c)==300, f'Clipping rows wrong: {cp}'
    assert c['clip_hits'].eq(0).all() and c['clip_enabled'].eq(0).all(), f'Nonzero/active clipping: {cp}'
    d=pd.read_csv(path)
    assert len(d)==76800, f'Moment rows wrong: {path}'
    assert not d.duplicated(KEYS).any(),f'Duplicated moment coordinate: {path}'
    d=d.sort_values(KEYS,kind='stable').reset_index(drop=True)
    assert np.array_equal(d['index'].unique(),np.arange(100)),path
    assert np.array_equal(d['reservoir'].unique(),np.arange(3)),path
    assert d['condition'].eq(0).all(),path
    assert np.array_equal(d['neuron'].unique(),np.arange(256)),path
    m1=d.m1.to_numpy(float)
    m2=d.m2.to_numpy(float)
    m3=d.m3.to_numpy(float)
    m4=d.m4.to_numpy(float)
    v=m2-m1*m1
    mu4=m4-4*m1*m3+6*m1*m1*m2-3*m1**4
    k4=M*M*((M+1)*mu4-3*(M-1)*v*v)/((M-1)*(M-2)*(M-3))
    err=(d.R4-d.kappa4-4*d.m1*d.kappa3).abs().max()
    assert err<1e-10,(path,err)
    assert np.isfinite(k4).all() and np.isfinite(v).all() and (v>0).all(),path
    return {'k4':k4.reshape(100,3,256), 'norm':(k4/v**2).reshape(100,3,256),
            'variance':v.reshape(100,3,256)}


def tsummary(x):
    x=np.asarray(x,float); assert len(x)==5
    mean=float(x.mean()); sem=x.std(ddof=1)/np.sqrt(len(x)); delta=float(t.ppf(.975,4)*sem)
    return mean,mean-delta,mean+delta


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('results/physica_a_supplement'))
    parser.add_argument('--out',type=Path,default=None)
    args=parser.parse_args()
    root=args.root.resolve(); out=(args.out or root/'submission_figures').resolve()
    out.mkdir(parents=True,exist_ok=True)
    consumed=set()
    cache={}
    for seed in SEEDS:
        for tf in TF_REPLICATED:
            for j4 in (0.,1.):
                cache[(tf,seed,j4)]=read_one(root,tf,seed,j4,consumed)
                print(f'PASS: tf={tf}, seed={seed}, J4={j4}',flush=True)
    rows=[]; contrasts=[]
    for tf in TF_REPLICATED:
        for r in range(3):
            values=[];norm=[];negative_fracs=[]
            for seed in SEEDS:
                a=cache[(tf,seed,0.)]; b=cache[(tf,seed,1.)]
                diff=(b['k4']-a['k4'])[:,r,:]
                values.append(float(diff.mean()))
                norm.append(float((b['norm']-a['norm'])[:,r,:].mean()))
                negative_fracs.append(float((diff.mean(axis=1)<0).mean()))
            mean,lo,hi=tsummary(values)
            rows.append({'tf':tf,'reservoir':f'K{r+1}','mean_delta_k4':mean,'ci95_lower':lo,'ci95_upper':hi,
                         'mean_delta_normalized':float(np.mean(norm)),'negative_image_fraction':float(np.mean(negative_fracs)),
                         'all_seed_deltas_negative':bool(np.all(np.array(values)<0)), 'n_seeds':5})
    rep=pd.DataFrame(rows)
    rep.to_csv(out/'p1d_replicated_time_summary.csv',index=False)
    for r in range(3):
        k=f'K{r+1}'
        d={tf:[float((cache[(tf,s,1.)]['k4']-cache[(tf,s,0.)]['k4'])[:,r,:].mean()) for s in SEEDS] for tf in TF_REPLICATED}
        for name,vals in [('early_0.6_minus_0.1',np.array(d[0.6])-np.array(d[0.1])),
                          ('late_1.0_minus_0.6',np.array(d[1.0])-np.array(d[0.6]))]:
            mean,lo,hi=tsummary(vals)
            contrasts.append({'reservoir':k,'contrast':name,'mean':mean,'ci95_lower':lo,'ci95_upper':hi,'same_sign':bool(np.all(vals<0) or np.all(vals>0))})
    pd.DataFrame(contrasts).to_csv(out/'p1d_temporal_contrasts.csv',index=False)
    print('Five-seed time response:\n',rep.to_string(index=False))

    scan_path=check_file(root/'p1d_scan'/'p1d_mechanism_scan_summary.csv',consumed)
    scan=pd.read_csv(scan_path)
    assert len(scan)==48,scan_path
    assert not scan.duplicated(['tf','J4','reservoir']).any()
    assert set(scan.reservoir)=={'K1','K2','K3'}
    # Original single-seed scan, distinguish from five-seed evidence in both caption and plot.
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(10.2,4.1),layout='constrained')
    for r in range(3):
        k=f'K{r+1}'
        sub=rep[rep.reservoir==k].sort_values('tf')
        y=sub.mean_delta_k4.to_numpy()*1e4
        ylo=(sub.mean_delta_k4-sub.ci95_lower).to_numpy()*1e4
        yhi=(sub.ci95_upper-sub.mean_delta_k4).to_numpy()*1e4
        ax1.errorbar(sub.tf,y,yerr=np.stack((ylo,yhi)),marker='o',capsize=3,linewidth=1.4,label=k)
        # Panel B uses exploratory one-seed full 16-condition scan at t=0.6
        b=scan[(scan.reservoir==k)&(np.isclose(scan.tf,0.6))].sort_values('J4')
        assert len(b)==4
        ax2.plot(b.J4,b.delta_k4_vs_linear*1e4,marker='o',linewidth=1.4,label=k)
    ax1.axhline(0,color='0.55',lw=.7,ls='--');ax2.axhline(0,color='0.55',lw=.7,ls='--')
    ax1.set(xlabel=r'Observation time $t_f$',ylabel=r'$\Delta k_4$  ($10^{-4}$)',title='(a) Time-resolved cumulant response')
    ax2.set(xlabel=r'Quartic coefficient $J_4$',ylabel=r'$\Delta k_4$  ($10^{-4}$)',title=r'(b) Quartic-strength scan at $t_f=0.6$')
    ax1.set_xticks(TF_REPLICATED);ax2.set_xticks(J4_SCAN)
    ax1.legend(frameon=False,fontsize=9)
    ax1.grid(color='0.86',lw=.55);ax2.grid(color='0.86',lw=.55)
    fig.savefig(out/'fig_p1d_cumulant_main.eps',format='eps',bbox_inches='tight',facecolor='white')
    fig.savefig(out/'fig_p1d_cumulant_main.pdf',bbox_inches='tight')
    fig.savefig(out/'fig_p1d_cumulant_main.png',dpi=300,bbox_inches='tight')
    plt.close(fig)

    # P1-E is exploratory; show accuracies in a supplement-ready figure, no invented CI.
    p1e=check_file(root/'p1e_pilot'/'analysis'/'p1e_readout_summary.csv',consumed)
    pilot=pd.read_csv(p1e)
    expected={'low_order','gaussian_m4','raw_m4','unbiased_k3','unbiased_k4'}
    assert set(pilot.representation)==expected
    assert len(pilot)==10
    label_map={'low_order':'Low order','gaussian_m4':'Gaussian surrogate','raw_m4':'Raw fourth moment','unbiased_k3':'Third cumulant','unbiased_k4':'Fourth cumulant'}
    fig,ax=plt.subplots(figsize=(7.8,3.75),layout='constrained')
    x=np.arange(5); width=.36
    for i,(j4,name) in enumerate([(0.,r'$J_4=0$'),(1.,r'$J_4=1$')]):
        d=pilot[np.isclose(pd.to_numeric(pilot.J4),j4)].set_index('representation').loc[list(expected) if False else ['low_order','gaussian_m4','raw_m4','unbiased_k3','unbiased_k4']]
        scores=d.test_accuracy.to_numpy(float)*100
        ax.bar(x+(i-.5)*width,scores,width,label=name)
    ax.set_xticks(x,[label_map[k] for k in ['low_order','gaussian_m4','raw_m4','unbiased_k3','unbiased_k4']],rotation=18,ha='right')
    ax.set_ylim(86,95)
    ax.set(ylabel='Pilot test accuracy (%)',title='Exploratory matched readout (500 test images)')
    ax.legend(frameon=False,ncol=2)
    ax.grid(axis='y',color='0.86',lw=.55)
    fig.savefig(out/'fig_p1e_pilot_readout.eps',format='eps',bbox_inches='tight',facecolor='white')
    fig.savefig(out/'fig_p1e_pilot_readout.pdf',bbox_inches='tight')
    fig.savefig(out/'fig_p1e_pilot_readout.png',dpi=300,bbox_inches='tight')
    plt.close(fig)

    sha={}
    for p in sorted(consumed):
        sha[str(p.relative_to(root) if p.is_relative_to(root) else p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    (out/'p1d_figure_source_sha256.json').write_text(json.dumps({'M':M,'seeds':SEEDS,'time_points_replicated':TF_REPLICATED,'source_sha256':sha},indent=2)+'\n')
    print('OK: EPS/PDF/PNG vector figures and source hashes written to',out)

if __name__=='__main__':main()
