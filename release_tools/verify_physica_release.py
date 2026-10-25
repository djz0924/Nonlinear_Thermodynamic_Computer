#!/usr/bin/env python3
"""Verify Physica A complete code/results archive (read-only except audit report)."""
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from consolidate_physica import (EXPECTED_CORE, EXPECTED_WEIGHTS, EXPECTED_CORRECT,
    PREDICTIONS, PAIRS, pred, hash_file, check_manifest_consistency, mc_exact)

def main():
    root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path('.').resolve()
    problems=[]; warnings=[]; out={}
    def error(x):problems.append(x);print('FAIL:',x,flush=True)
    def warn(x):warnings.append(x);print('WARN:',x,flush=True)
    manifest=root/'checksums/file_manifest.tsv'
    if not manifest.is_file():sys.exit('Missing staged file manifest')
    with manifest.open(newline='') as f: rows=list(csv.DictReader(f,delimiter='\t'))
    for row in rows:
        file=root/row['path']
        if not file.is_file():error('Missing staged file '+row['path']);continue
        if file.stat().st_size!=int(row['bytes']) or hash_file(file)!=row['sha256']:
            error('Hash/size mismatch '+row['path'])
    if not problems:print('PASS: copy SHA256 manifest:',len(rows),'files',flush=True)
    src=root/'original_9699'
    for name,hexhash in EXPECTED_WEIGHTS.items():
        p=src/'artifacts/weights_60k'/f'{name}_60k.bin'
        if not p.is_file() or hash_file(p)!=hexhash:error('Physical weight missing/SHA mismatch '+name)
        else:print('PASS: physical weight',name,flush=True)
    for rel,expected in EXPECTED_CORE.items():
        p=src/rel
        if not p.is_file() or hash_file(p)!=expected:error('Canonical original 96.99% checksum mismatch '+rel)
        else:print('PASS: canonical SHA',rel,flush=True)
    try:
        a=check_manifest_consistency(src)
        print('PASS: exact K1/K2/K3 feature manifest mapping on train/test',flush=True)
    except Exception as e:error('Feature source manifest: '+str(e))
    code=src/'src/readout_trainer.cpp'
    if not code.is_file():error('Missing readout_trainer.cpp')
    elif not re.search(r'feature_std\.assign\s*\(\s*static_cast<std::size_t>\(D\)\s*,\s*0\.0\s*\)',code.read_text()):
        error('Original readout feature standardization accumulator is not 0.0')
    else:print('PASS: original readout uses 0.0 SD accumulator',flush=True)
    preds={}
    for name,relative in PREDICTIONS.items():
        try:
            d=pred(src/relative)
            correct=sum(a==b for a,b in d.values())
            if len(d)!=10000 or correct!=EXPECTED_CORRECT[name]:
                error(f'{name}: {correct}/{len(d)} != {EXPECTED_CORRECT[name]}/10000')
            else:print('PASS:',name,f'{correct}/10000',flush=True)
            preds[name]=d
            out[name]={'n':len(d),'correct':correct,'accuracy':correct/10000}
        except Exception as e:error(f'Prediction {name}: {e}')
    if len(preds)==len(PREDICTIONS):
        joint=preds['joint']
        for name,d in preds.items():
            if d.keys()!=joint.keys():error(name+' prediction row indices differ')
            elif any(d[k][0]!=joint[k][0] for k in joint):error(name+' has different MNIST labels')
        for name,(left,right,bb,cc,both) in PAIRS.items():
            a,b=preds[left],preds[right]
            ids=set(a)&set(b)
            corrected=sum(a[k][0]!=a[k][1] and b[k][0]==b[k][1] for k in ids)
            introduced=sum(a[k][0]==a[k][1] and b[k][0]!=b[k][1] for k in ids)
            common=sum(a[k][0]!=a[k][1] and b[k][0]!=b[k][1] for k in ids)
            p=mc_exact(corrected,introduced)
            out[name]={'corrected':corrected,'introduced':introduced,'common_wrong':common,'p':p}
            if (corrected,introduced,common)!=(bb,cc,both):error(name+f' got {(corrected,introduced,common)}')
            else:print('PASS:',name,corrected,introduced,common,f'p={p:.8g}',flush=True)
    for path in [root/'physica_a_physics/results/physica_a_supplement',
                 root/'physica_a_physics/p1d_replicated_time_summary.csv',
                 root/'physica_a_physics/p1d_temporal_contrasts.csv']:
        if not path.exists():warn('Physical result/source absent: '+str(path.relative_to(root)))
    stats={'status':'FAIL' if problems else 'PASS','problems':problems,'warnings':warnings,'metrics':out,
           'hash_files_verified':len(rows)}
    dest=root/'checksums/audit_result.json'
    dest.write_text(json.dumps(stats,indent=2,ensure_ascii=False)+'\n')
    print('AUDIT',stats['status'],'| issues:',len(problems),'warnings:',len(warnings),flush=True)
    print('NOTE: Audit verifies saved data, not a new physics simulation or provenance of a historical compiled binary.')
    if problems:sys.exit(2)
    if warnings:sys.exit(3)
if __name__=='__main__':main()
