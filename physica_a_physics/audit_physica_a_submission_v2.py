#!/usr/bin/env python3
"""Read-only audit of Physica A LaTeX vs LOCAL public package, simulation code, and pilot predictions.
Usage: python audit_physica_a_submission.py --root . --tex 'PhysicaA_P1CD_revised_git_aligned.tex'
No GPU calculation, network access, or file modification (except audit report).
"""
import argparse
from pathlib import Path
import csv
import json
import hashlib
import re
from collections import Counter
from scipy.stats import binomtest
import numpy as np
import pandas as pd


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def read_fusion_csv(path):
    """Parse archival fusion CSV with an unquoted comma-separated fusion_rule.

    Keep first two and final three schema columns fixed; join only the
    intervening pieces into fusion_rule. Fail loudly for invalid numeric tails.
    This does NOT rewrite or silently normalize the original CSV on disk.
    """
    records=[]
    with path.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.reader(f)
        header=next(reader)
        expected=['method','feature_or_readout_space','fusion_rule',
                  'test_correct','test_total','test_accuracy']
        if header != expected:
            raise ValueError(f'Unexpected fusion CSV header: {header!r}')
        for rowno,row in enumerate(reader,start=2):
            if not row: continue
            if len(row)<6:
                raise ValueError(f'Fusion CSV row {rowno} has {len(row)} fields')
            fixed=[row[0],row[1],','.join(row[2:-3]),*row[-3:]]
            try:
                fixed[3]=int(fixed[3]); fixed[4]=int(fixed[4]); fixed[5]=float(fixed[5])
            except ValueError as exc:
                raise ValueError(f'Fusion CSV row {rowno} invalid numeric tail: {row!r}') from exc
            records.append(dict(zip(expected,fixed)))
    return pd.DataFrame.from_records(records,columns=expected)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--tex',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('results/physica_a_supplement/submission_audit.md'))
    a=p.parse_args()
    root=a.root.resolve(); tex=a.tex
    if not tex.is_absolute(): tex=(root/tex).resolve()
    if not tex.is_file(): raise SystemExit(f'LaTeX file not found: {tex}')
    s=tex.read_text(errors='replace')
    lines=[]; critical=[]; needs=[]
    def log(title,details): lines.append(f'### {title}\n{details}\n')
    log('Audit scope',f'- TeX: `{tex}` (SHA256 `{digest(tex)}`)\n- Repo: `{root}`\n- Data checks are conditional on local files. This is NOT a claim of successful original experiment reproduction.')

    expected={
      'main_ablation_full.csv':'dmr',
      'moment_order_ablation_full.csv':'m1_m2_m4',
      'fusion_comparison_full.csv':'DMR-TRS-FL proposed',
      'wrong_set_overlap_full.csv':'K2_vs_K1K2K3',
    }
    source=root/'paper_final_v10_3_full_test'/'results'
    if not source.is_dir():
        critical.append('Missing local public-package results: paper_final_v10_3_full_test/results/*.csv')
        log('Main reported accuracy','Unable to check original full-test results in this working tree. Current public GitHub snapshot reports 9695/10000; copy the source package or provide the actual 9699-run artifacts.')
    else:
        paths=[source/x for x in expected]
        if not all(x.exists() for x in paths):
            critical.append('Some public-package CSV files are missing: '+', '.join(str(x) for x in paths if not x.exists()))
        else:
            main=pd.read_csv(source/'main_ablation_full.csv')
            moment=pd.read_csv(source/'moment_order_ablation_full.csv')
            fusion=read_fusion_csv(source/'fusion_comparison_full.csv')
            log('Fusion CSV parser', 'Parsed archival fusion_rule, including unquoted internal commas, without modifying source files.')
            overlap=pd.read_csv(source/'wrong_set_overlap_full.csv')
            a1=main.loc[main.model.eq('K1K2K3') & main.category.eq('dmr')]
            a2=moment.loc[moment.feature_channels.eq('m1_m2_m4')]
            a3=fusion.loc[fusion.method.eq('DMR-TRS-FL proposed')]
            if not (len(a1)==len(a2)==len(a3)==1):
                critical.append('Could not uniquely identify full-test model across three CSVs')
            else:
                nums=[int(x.test_correct.iloc[0]) for x in (a1,a2,a3)]
                if len(set(nums))>1: critical.append(f'Main CSVs disagree on correct count: {nums}')
                n=nums[0]
                log('Archived full-test correct count',f'Main/ablation/fusion CSVs: {nums}; accuracy {n/10000:.4%}.')
                if f'{n:,}' not in s or f'{100*n/10000:.2f}' not in s:
                    critical.append(f'TeX does not consistently use archived correct count {n} and accuracy {n/100:.2f}%')
                errrow=overlap.loc[overlap.model_pair.eq('K2_vs_K1K2K3')]
                if len(errrow)==1:
                    er=errrow.iloc[0]
                    corrected=int(er.EA-er.intersection)
                    introduced=int(er.EB-er.intersection)
                    pv=float(binomtest(min(corrected,introduced),corrected+introduced).pvalue)
                    log('Paired McNemar audit',f'Corrected errors {corrected}, newly introduced errors {introduced}, exact two-sided p={pv:.8f}.')
                    if (int(er.EB) != 10000-n or int(er.union)!=int(er.EA+er.EB-er.intersection)):
                        critical.append('Wrong-set table internally inconsistent with accuracy or union')
                    if str(introduced)+' new errors' not in s:needs.append('Check TeX text for newly introduced errors: expected '+str(introduced))
                    if f'{pv:.3f}' not in s:needs.append('Update all McNemar p values to '+f'{pv:.3f}')
                for _,r in overlap.iterrows():
                    if int(r.union)!=int(r.EA+r.EB-r.intersection):
                        critical.append('Overlap union identity fails for '+str(r.model_pair))
                log('Public result source hashes','\n'.join(f'- `{pp.name}` SHA256 `{digest(pp)}`' for pp in paths))
    if '96.99' in s or '9,699' in s:
        needs.append('TeX contains 96.99% or 9699; if the archived experiment is 9695, reconcile these claims (including EPS/PGF figures).')
    if '96.95' in s and '96.99' not in s:
        needs.append('Check original time/temperature response figure: nominal kBT=0.1,t_f=1 point may have come from a distinct 96.99% run. It was NOT independently audited.')

    # Formula checks in source and drift, no numerical execution.
    cu=root/'src'/'thermo_network_cuda.cu'
    maincpp=root/'src'/'main.cpp'
    params=root/'include'/'thermo_params.hpp'
    code=[]
    if cu.exists():
        c=cu.read_text(errors='replace')
        for token in ['-2.0 * J2 * xi','-4.0 * J4 * xi * xi * xi','p.noise_scale()','clip_dev(xn']:
            found = (token in c) or (
                token == '-4.0 * J4 * xi * xi * xi'
                and bool(re.search(
                    r'-\s*4(?:\.0)?\s*\*\s*J4\s*\*\s*xi\s*\*\s*xi\s*\*\s*xi',
                    c
                ))
            )
            code.append((token,found))
            if not found:needs.append(f'C++ drift/trajectory code anchor not found `{token}`; inspect manually')
    else:
        critical.append(f'CUDA implementation missing locally: {cu}')
    if params.exists():
        q=params.read_text(errors='replace')
        if 'sqrt' not in q and 'noise_scale' not in q: needs.append('Check noise convention in include/thermo_params.hpp')
    if maincpp.exists():
        c=maincpp.read_text(errors='replace')
        if '--moment-diagnostics' not in c or '--no-clip' not in c:
            needs.append('Server P1-C diagnostic CLI patch is not in current code revision')
    log('Source physics checks','\n'.join(f'- `{k}`: {"found" if ok else "NOT FOUND"}' for k,ok in code))

    # Verify existing P1-E prediction artifact, if present. No retraining.
    pilot=root/'results'/'physica_a_supplement'/'p1e_pilot'/'analysis'
    pred=pilot/'p1e_test_predictions.csv'; summary=pilot/'p1e_readout_summary.csv'
    if pred.exists() and summary.exists():
        d=pd.read_csv(pred); summ=pd.read_csv(summary)
        ys=d.label.to_numpy()
        linesacc=[]
        for _,r in summ.iterrows():
            j4=str(r.J4)
            if j4 in ('0','1'):j4 += '.0'
            name=f'J4_{j4}_{r.representation}'
            if name not in d.columns:
                critical.append(f'Prediction column missing: {name}');continue
            correct=int(np.sum(d[name].to_numpy()==ys))
            if correct!=int(r.test_correct):critical.append(f'Predictions disagree with P1E summary for {name}: {correct} vs {int(r.test_correct)}')
            linesacc.append(f'- `{name}` {correct}/{len(d)} ({correct/len(d):.2%})')
        log('P1-E pilot prediction audit','\n'.join(linesacc))
    else:
        needs.append('P1-E pilot prediction/summary CSV absent from working tree; cannot independently verify reported pilot percentages')

    # External files referenced by LaTeX.
    figures=re.findall(r'\\includegraphics(?:\[[^]]*\])?\s*\{([^}]+)\}',s)
    missing=[]
    for name in figures:
        # Relative to tex directory, as in normal LaTeX compilation.
        q=tex.parent/name
        options=[q] if q.suffix else [q.with_suffix(e) for e in ('.pdf','.png','.eps','.jpg')]
        if not any(x.exists() for x in options):missing.append(name)
    if missing:
        needs.append('Missing LaTeX figure files (copy from server / generate): '+', '.join(missing))
    else:
        log('Figures',f'All {len(figures)} referenced graphics files present beside LaTeX.')
    if not (tex.parent/'cas-refs.bib').exists():needs.append('Missing `cas-refs.bib` next to TeX (may exist in your original project)')
    log('Submission blockers','\n'.join(f'- CRITICAL: {x}' for x in critical) if critical else '- No mandatory numerical contradictions found among accessible files.')
    log('Manual verification needed','\n'.join(f'- {x}' for x in needs) if needs else '- No additional obvious checks.')
    log('Before submission', '- If a local 9699-run exists, identify its complete feature/readout/prediction artifacts, executable commit, weights and seeds; otherwise align all results to the reproducible 9695 package.\n- Independently verify time-temperature EPS panel and all PGF plots.\n- Check original full-test optimizer and data preprocess conventions; the 2000/500/500 ridge pilot must be reported separately.\n- Regenerate figures from archived numeric data and deposit their source hashes.\n- Do not claim that the five-seed intervals vary reservoir weights or input images.')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    report='# Physica A submission consistency audit\n\n'+'\n'.join(lines)
    a.out.write_text(report)
    print(report[:20000]); print('Report:',a.out)
    if critical: print('AUDIT STATUS: BLOCKED (critical items)')
    elif needs: print('AUDIT STATUS: MANUAL CHECKS REMAIN')
    else: print('AUDIT STATUS: PASS for checked assets')

if __name__=='__main__':main()
