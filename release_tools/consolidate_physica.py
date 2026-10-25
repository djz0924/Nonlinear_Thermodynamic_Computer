#!/usr/bin/env python3
"""Create a single, non-destructive Physica A original-code/results archive.

Does not run any simulation, alter originals, or push to GitHub.
Requires Python >=3.9, standard library only.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

EXPECTED_WEIGHTS = {
    'K1': '5387215048a4bebd570d0dbc162cfc3d07a68cb8934a78123657f6775d272cc9',
    'K2': '3139c94de6aac19aecb26ad006323e9cb1b5dbd2f3b0d81dcc57500c23bf72c4',
    'K3': 'e84ac56f00a80803022ab429eea7bfad8cb8ff09ef0111e0b25bb822067a3428',
}
EXPECTED_CORE = {
    'paper_60k10k/scans/conditions/kBT_0p1_tf_1p0/features_train60000/features.csv': 'cfd290677e08e1ff1b915caca040ba5460826c620299788c0038f96cf3f0074b',
    'paper_60k10k/scans/conditions/kBT_0p1_tf_1p0/features_test10000/features.csv': '13e5ae851ab0a3b8a82179bb666ef111b7b7db0177dd02f02158266de02024af',
    'paper_60k10k/scans/conditions/kBT_0p1_tf_1p0/readout/readout_weights.csv': '9bd1c032089a60f48098c4f5ed4b8997ebee6d108cc403192866a400b42503f0',
    'paper_60k10k/scans/conditions/kBT_0p1_tf_1p0/eval_test10000/feature_file_predictions.csv': 'b7351034ffd59dabc5f5701a271236a88c2e4290b6f97fded716f4e7d77ff37b',
}
# Paths are relative to original_9699 root
PREDICTIONS = {
 'joint': 'paper_60k10k/scans/conditions/kBT_0p1_tf_1p0/eval_test10000/feature_file_predictions.csv',
 'K1': 'paper_60k10k/verify_K1K3_6QBtQ3/K1_eval/feature_file_predictions.csv',
 'K2': 'paper_60k10k/verify_K2_matched_W6WE5S/eval/feature_file_predictions.csv',
 'K3': 'paper_60k10k/verify_K1K3_6QBtQ3/K3_eval/feature_file_predictions.csv',
 'late_fusion': 'paper_60k10k/verification_9699/late_fusion_equal/logits_ensemble_predictions.csv',
 'm1': 'paper_60k10k/verify_moment_ablation_Hg9hFX/m1_eval/feature_file_predictions.csv',
 'm1_m2': 'paper_60k10k/verify_moment_ablation_Hg9hFX/m1_m2_eval/feature_file_predictions.csv',
}
EXPECTED_CORRECT = {'joint':9699,'K1':9575,'K2':9637,'K3':9577,'late_fusion':9663,'m1':9367,'m1_m2':9701}
PAIRS={
 'joint_vs_K1':('K1','joint',179,55,246),
 'joint_vs_K2':('K2','joint',136,74,227),
 'joint_vs_K3':('K3','joint',192,70,231),
 'joint_vs_late':('late_fusion','joint',85,49,252),
 'm1_to_m1m2':('m1','m1_m2',388,54,245),
 'm1m2_to_full':('m1_m2','joint',25,27,274),
}
IGNORE_DIRS={'.git','__pycache__','.tox','.venv','venv','.cache','node_modules','CMakeFiles'}
BLOCK_NAMES={'.env','.netrc','id_rsa','id_ed25519','credentials.json','token.json','config_secret.json'}
BLOCK_SUFFIX={'.pem','.key','.p12','.pfx','.pyc','.o','.a','.so','.d','.swp','.swo'}
SRC_TREES=['src','include','configs','scripts','tests','splits','external','data','paper_60k10k',
           'verification_9699_lqhAE0','artifacts/weights_60k','figures','figure1_aps_outputs_refined']
AUX_TREES=['src','include','scripts','tests','results']
SRC_SUFFIX={'.py','.sh','.cpp','.hpp','.h','.cu','.cuh','.c','.yml','.yaml','.toml','.json','.md','.txt','.eps','.png','.pdf','.csv'}
AUX_SUFFIX=SRC_SUFFIX | {'.svg','.ipynb','.dat'}
BIG_SUFFIX={'.csv','.bin','.npy','.npz','.h5','.hdf5','.parquet','.pt','.pth','.dat','.zip','.tar','.gz'}

def is_child(p,root):
    try:p.resolve().relative_to(root.resolve());return True
    except ValueError:return False

def hash_file(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for blk in iter(lambda:f.read(8<<20),b''):h.update(blk)
    return h.hexdigest()

def pred(p):
    with p.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        fields={x.strip().lower():x for x in (reader.fieldnames or []) if x}
        def col(options,optional=False):
            for name in options:
                if name in fields:return fields[name]
            if optional:return None
            raise ValueError(f'Missing prediction column in {p}: {options}; found {list(fields)}')
        ix=col(['index','sample_index','idx','image_index','image_id','sample_id'],True)
        label=col(['label','true_label','y_true','ground_truth','target'])
        estimate=col(['predicted','prediction','pred','predicted_label','y_pred','prediction_label'])
        rows={}
        for rownum,row in enumerate(reader):
            k=int(row[ix]) if ix else rownum
            if k in rows:raise ValueError(f'Duplicate sample index in {p}: {k}')
            rows[k]=(int(row[label]),int(row[estimate]))
        return rows

def mc_exact(a,b):
    from math import comb
    n=a+b
    if not n:return 1.0
    return min(1.,2*sum(comb(n,k) for k in range(min(a,b)+1))/2**n)

def check_manifest_consistency(src):
    base=src/'paper_60k10k/scans/conditions/kBT_0p1_tf_1p0'
    req={'K1':('artifacts/weights_60k/K1_60k.bin',0,767),
         'K2':('artifacts/weights_60k/K2_60k.bin',768,1535),
         'K3':('artifacts/weights_60k/K3_60k.bin',1536,2303)}
    out=[]
    for part in ['features_train60000','features_test10000']:
        file=base/part/'response_spectrum_manifest.csv'
        if not file.is_file():raise RuntimeError('Missing original feature manifest: '+str(file))
        with file.open(newline='') as f: rows=list(csv.DictReader(f))
        if len(rows)!=3:raise RuntimeError(f'{file}: expected 3 reservoir blocks')
        for name,row in zip(req,rows):
            rpath,a,b=req[name]
            checks=[row['weights_file']==rpath,
                    int(row['feature_start'])==a,
                    int(row['feature_end'])==b,
                    row['moment_basis']=='raw124',
                    float(row['kBT'])==0.1,
                    float(row['tf'])==1.0,
                    float(row['J2'])==1.0,
                    float(row['J4'])==1.0]
            if not all(checks):raise RuntimeError(f'{file}: mismatch for {name}: {row}')
            out.append({'subset':part,'reservoir':name,'source_weight':rpath,'start':a,'end':b})
    return out

def build_inventory(src,aux,extras):
    files={}; missing=[]; covered=set(); blocked=[]
    def add(p,target):
        if p.is_symlink():blocked.append(str(p));return
        if not p.is_file():return
        if p.name in BLOCK_NAMES or p.suffix in BLOCK_SUFFIX:return
        dest=Path(target).as_posix()
        if dest in files and files[dest]!=p:raise RuntimeError(f'Duplicate destination: {dest}')
        files[dest]=p
        covered.add(str(p.resolve()))
    def walk_tree(source,target):
        if not source.is_dir():missing.append(str(source));return
        for root,dirs,names in os.walk(source,followlinks=False):
            base=Path(root)
            dirs[:]=sorted(d for d in dirs if d not in IGNORE_DIRS and not d.startswith('build_') and not (base/d).is_symlink())
            for name in sorted(names):
                f=base/name
                add(f,Path(target)/f.relative_to(source))
    for sub in SRC_TREES:
        walk_tree(src/sub,Path('original_9699')/sub)
    for f in sorted(src.iterdir()):
        if f.is_file() and (f.name in {'CMakeLists.txt','requirements.txt','environment.yml','LICENSE','.gitignore'} or f.suffix in SRC_SUFFIX):
            add(f,Path('original_9699')/f.name)
    for sub in AUX_TREES:
        walk_tree(aux/sub,Path('physica_a_physics')/sub)
    for f in sorted(aux.iterdir()):
        if f.is_file() and (f.name in {'CMakeLists.txt','LICENSE','.gitignore'} or f.suffix in AUX_SUFFIX):
            add(f,Path('physica_a_physics')/f.name)
    # If an old extras map contains a source not already covered, preserve it in extras_unclassified/
    # and explicitly report that it should be reviewed before upload.
    uncovered=[]; unmapped=[]
    if extras:
        for n,line in enumerate(extras.read_text().splitlines(),1):
            if not line.strip() or line.lstrip().startswith('#'):continue
            parts=line.split('\t')
            if len(parts)!=2:raise RuntimeError(f'Bad extras_map.tsv line {n}: expected two TAB fields')
            dest,absolute=parts
            p=Path(absolute).expanduser()
            if not p.is_file():unmapped.append({'line':n,'path':str(p)});continue
            if str(p.resolve()) not in covered:
                # stage under a safe and noncolliding destination
                r=Path(dest)
                if r.is_absolute() or '..' in r.parts:raise RuntimeError(f'Unsafe extras target line {n}: {dest}')
                add(p,Path('extras_unclassified')/r)
                uncovered.append({'path':str(p),'staged_to':str(Path('extras_unclassified')/r)})
    return files,missing,blocked,uncovered,unmapped

def preflight(src,aux):
    fail=[]
    for d in [src,aux]:
        if not d.is_dir():fail.append('Missing source directory: '+str(d))
    if fail:return fail,[]
    try:identities=check_manifest_consistency(src)
    except Exception as e:fail.append(str(e));identities=[]
    for key,val in EXPECTED_WEIGHTS.items():
        p=src/'artifacts/weights_60k'/f'{key}_60k.bin'
        if not p.is_file():fail.append('Missing physical weight: '+str(p))
        elif hash_file(p)!=val:fail.append('Physical reservoir SHA mismatch: '+str(p))
    for rel,expected in EXPECTED_CORE.items():
        path=src/rel
        if not path.is_file():fail.append('Missing 96.99% canonical file: '+rel)
        elif hash_file(path)!=expected:fail.append('Canonical 96.99% SHA mismatch: '+rel)
    for label,rel in PREDICTIONS.items():
        if not (src/rel).is_file():fail.append('Missing prediction '+label+': '+rel)
    if not (src/'src/readout_trainer.cpp').is_file():fail.append('Missing readout source')
    return fail,identities

def make_lfs_attributes(files):
    attrs=['# Stage all binary and bulky arrays with Git LFS. Check remote quota before push.']
    for suffix in sorted(BIG_SUFFIX):attrs.append(f'*{suffix} filter=lfs diff=lfs merge=lfs -text')
    return '\n'.join(attrs)+'\n'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--src',type=Path,required=True)
    parser.add_argument('--aux',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--extras-map',type=Path,help='previous 715-row extras TSV; validate coverage')
    parser.add_argument('--manuscript-tex',type=Path,help='optional exact final manuscript, copied without editing')
    parser.add_argument('--apply',action='store_true',help='actually copy files; default only previews')
    args=parser.parse_args()
    src=args.src.expanduser().resolve();aux=args.aux.expanduser().resolve()
    out=args.out.expanduser().resolve()
    if out.exists():parser.error('Refusing existing output directory (no mixing or overwrite): '+str(out))
    if is_child(out,src) or is_child(out,aux):parser.error('Output must be outside original experiment roots')
    errors,weights=preflight(src,aux)
    if errors:
        for error in errors:print('ERROR:',error,file=sys.stderr)
        sys.exit(2)
    files,missing,blocked,uncovered,unmapped=build_inventory(src,aux,args.extras_map)
    # Include the exact release procedure and verifier with the archive.
    tool_dir=Path(__file__).resolve().parent
    for script in ('consolidate_physica.py','verify_physica_release.py'):
        file=tool_dir/script
        if file.is_file():files['release_tools/'+script]=file
    if args.manuscript_tex:
        if not args.manuscript_tex.is_file():parser.error('Missing manuscript: '+str(args.manuscript_tex))
        files['manuscript/final.tex']=args.manuscript_tex.resolve()
    if unmapped:
        print('ERROR: extras_map sources not found:',len(unmapped),file=sys.stderr)
        for item in unmapped[:20]:print(' ',item,file=sys.stderr)
        sys.exit(3)
    sizes=Counter()
    total=0
    for dest,path in files.items():
        amount=path.stat().st_size;total+=amount
        sizes[dest.split('/')[0]]+=amount
    print(f'INVENTORY: {len(files)} distinct files; {total/2**30:.2f} GiB')
    for k,v in sorted(sizes.items()):print(f'  {k}: {v/2**30:.2f} GiB')
    print('PREVIOUS EXTRAS MAP:',f'{len(uncovered)} previously uncovered sources staged as extras_unclassified')
    print('OPTIONAL MISSING DIRECTORIES:',len(missing))
    for p in missing:print('  MISSING OPTIONAL',p)
    if blocked:print('SKIPPED SYMLINKS:',len(blocked))
    free=shutil.disk_usage(out.parent).free
    print(f'FREE SPACE: {free/2**30:.2f} GiB')
    if not args.apply:
        print('DRY RUN ONLY: re-run same command with --apply to create the directory')
        return
    if total>0.8*free:
        sys.exit('STOP: estimated release exceeds 80% of available disk space')
    out.mkdir(parents=True)
    manifest=[];by_source={}
    check_sums=out/'checksums';check_sums.mkdir()
    try:
        for idx,(dest,source) in enumerate(sorted(files.items()),1):
            final=out/dest
            final.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,final)
            if final.stat().st_size!=source.stat().st_size:
                raise RuntimeError('Copy size mismatch: '+dest)
            sh=hash_file(final)
            manifest.append({'path':dest,'bytes':final.stat().st_size,'sha256':sh,
                             'source_group':'original_9699' if dest.startswith('original_9699/') else
                             'physica_a_physics' if dest.startswith('physica_a_physics/') else
                             'extra_or_manuscript'})
            by_source[str(source.resolve())]=dest
            if idx%50==0 or idx==len(files):print(f'COPIED {idx}/{len(files)} | {dest}',flush=True)
        # SHA manifest excludes itself and generated metadata to avoid cyclic hashing.
        with (check_sums/'SHA256SUMS.txt').open('w') as f:
            for r in manifest:f.write(f'{r["sha256"]}  {r["path"]}\n')
        with (check_sums/'file_manifest.tsv').open('w',newline='') as f:
            w=csv.DictWriter(f,delimiter='\t',fieldnames=['path','bytes','sha256','source_group'])
            w.writeheader();w.writerows(manifest)
        (check_sums/'weights_mapping.json').write_text(json.dumps({
            'weights':EXPECTED_WEIGHTS,'manifest_rows':weights
        },indent=2)+'\n')
        (check_sums/'inventory_summary.json').write_text(json.dumps({
            'file_count':len(manifest),'bytes':sum(x['bytes'] for x in manifest),
            'created_at_utc':datetime.now(timezone.utc).isoformat(),
            'missing_optional_directories':missing,'skipped_symlinks':blocked,
            'previously_uncovered_extras':uncovered,
            'source_paths_not_staged_from_extras':unmapped,
            'note':'Copied snapshot; not an independent rerun or proof of historical binary provenance'
        },indent=2,ensure_ascii=False)+'\n')
        (out/'.gitattributes').write_text(make_lfs_attributes(files))
        (out/'RESULTS_INDEX.md').write_text('''# Paper-to-artifact index (paths relative to this release)

This is a candidate map from the verified experiment directories. Check exact
figure-building commands and numerical source files against the final figure scripts.

| Paper item | Main artifact family |
|---|---|
| Table 1, numerical variability | `physica_a_physics/results/physica_a_supplement/convergence*/` and analysis CSV |
| Table 2, quartic fourth cumulant | `physica_a_physics/results/physica_a_supplement/`, `p1d_replicated_time_summary.csv`, `p1d_temporal_contrasts.csv` |
| Table 3, moment-order ablation | `original_9699/paper_60k10k/verify_moment_ablation_Hg9hFX/` |
| Table 4, joint vs late fusion | `original_9699/paper_60k10k/verification_9699/late_fusion_equal/` |
| Table 5, K1/K2/K3/joint | `original_9699/paper_60k10k/verify_K1K3_6QBtQ3/`, `verify_K2_matched_W6WE5S/` |
| Table 6, paired Jaccard | `original_9699/paper_60k10k/verification_9699/` |
| Figure 3, cumulant | `physica_a_physics/fig_p1d_cumulant_main.*`, `build_p1d_figures*.py` |
| Figure 4, pilot | `physica_a_physics/fig_p1e_pilot_readout.*` and Physica A results |
| Figure 5, time / temperature | `original_9699/paper_60k10k/scans/`, `physica_a_physics/results/` |
| Figures 6–7 | TikZ within final manuscript (optional manuscript copy) and paired evaluation CSV |

Full original source and original results stay in their original relative
path layout; no 96.95% archives, PRE v2 stages, or Fashion-MNIST were added.
''')
        lfs_files=[row for row in manifest if Path(row['path']).suffix.lower() in BIG_SUFFIX]
        oversize_plain=[row for row in manifest if row['bytes']>=95_000_000
                        and Path(row['path']).suffix.lower() not in BIG_SUFFIX]
        with (check_sums/'GITHUB_LFS_PREFLIGHT.md').open('w') as f:
            f.write('# GitHub LFS capacity preflight\n\n')
            f.write(f"Total candidate LFS files: {len(lfs_files)}\n\n")
            f.write(f"Total LFS data: {sum(x['bytes'] for x in lfs_files)/2**30:.2f} GiB\n\n")
            f.write('GitHub account LFS storage/bandwidth quota and per-file limits MUST be checked.\n\n')
            f.write(f"Regular Git files near/over 95 MB: {len(oversize_plain)}\n\n")
            for item in oversize_plain:f.write(f"- {item['bytes']} {item['path']}\n")
            f.write('\nDo NOT blindly `git add .` and push until all large files are tracked and the remote quota supports them.\n')
        if oversize_plain:
            print('WARNING: oversized files not covered by provided LFS patterns:',len(oversize_plain),flush=True)
        (out/'README.md').write_text('''# Physica A — original code and numerical result archive

This directory preserves the original 96.99% MNIST experiment sources and
its complete `paper_60k10k` run tree, the physical K1/K2/K3 weights, and the
Physica A physics-analysis code and numerical results.

* `original_9699/`: original source layout, weights, MNIST and complete scans
* `physica_a_physics/`: physical controls (P1-C/P1-D etc.), plots, scripts, results
* `checksums/`: source-preserving SHA256 manifest, weights/blocks map, audit
* `manuscript/`: optional exact submitted text, unchanged
* `extras_unclassified/`: separately review any mapped file not covered by roots

This is a copy of saved artifacts, not an independent rerun. Old 96.95% and
PRE v2 Stage 8-16 results are intentionally not included. All statistical
claims are conditional on the original fixed reservoir/readout realizations.

Run `python3 verify_physica_release.py .` after copying the companion checker
into this directory. Check large-file size and Git LFS quotas before GitHub push.
Do not push before verification, private-data review, and LFS capacity check.
''')
        print('SUCCESS: staged archive',out)
    except Exception:
        print('INCOMPLETE OUTPUT (do not publish): '+str(out),file=sys.stderr)
        raise
if __name__=='__main__':main()
