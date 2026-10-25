#!/usr/bin/env python3
"""P1-C patch for the audited 2026-10-19 thermo_cpp sources.
Run from repository root. Creates versioned backups, checks anchors, then writes all changes.
"""
from pathlib import Path
from datetime import datetime
import re, shutil, sys

ROOT=Path.cwd()
PATHS=['src/thermo_network_cuda.cu','src/response_spectrum.cpp','src/main.cpp','include/thermo_cuda.hpp','include/thermo_params.hpp']
for p in PATHS:
    if not (ROOT/p).is_file(): sys.exit(f'ERROR missing {p}; run from project root')
src={p:(ROOT/p).read_text() for p in PATHS}
if 'P1C_DIAGNOSTICS_PATCH_V1' in src['src/thermo_network_cuda.cu']:
    sys.exit('ERROR: P1-C patch already applied; refusing to patch twice')

def once(s,old,new,tag):
    n=s.count(old)
    if n!=1: raise RuntimeError(f'{tag}: expected one exact anchor, found {n}: {old[:100]!r}')
    return s.replace(old,new,1)

def fn_end(s,start):
    brace=s.find('{',start)
    if brace<0: raise RuntimeError('function brace not found')
    depth=0
    for i in range(brace,len(s)):
        if s[i]=='{': depth+=1
        if s[i]=='}':
            depth-=1
            if depth==0: return i+1
    raise RuntimeError('unbalanced function')

try:
    # (A) Network params flags, defaults preserved.
    p='include/thermo_params.hpp'; s=src[p]
    match=re.search(r'\bstruct\s+ThermoNetworkParams\s*\{',s)
    if not match: raise RuntimeError('ThermoNetworkParams definition not found')
    s=s[:match.end()]+ '\n    bool p1c_moment_diagnostics = false; // P1C_DIAGNOSTICS_PATCH_V1\n' +s[match.end():]
    src[p]=s

    # (B) CLI; no-clip only on explicit flag; diagnostic via param flag.
    p='src/main.cpp'; s=src[p]
    s=once(s,'    bool use_clip = false;','    bool use_clip = false;\n    bool no_clip = false;\n    bool moment_diagnostics = false;', 'CLI fields')
    s=once(s,'        else if (key == "--clip-x") { a.use_clip = true; a.clip_x = std::stod(need("--clip-x")); }',
       '        else if (key == "--clip-x") { a.use_clip = true; a.clip_x = std::stod(need("--clip-x")); }\n        else if (key == "--no-clip") a.no_clip = true;\n        else if (key == "--moment-diagnostics") a.moment_diagnostics = true;', 'CLI parser')
    s=once(s,'    p.use_clip = true;\n    p.clip_x = args.use_clip ? args.clip_x : 4.0;',
       '    if (args.no_clip && args.use_clip) throw std::runtime_error("--no-clip conflicts with --clip-x");\n    p.use_clip = !args.no_clip;\n    p.clip_x = args.use_clip ? args.clip_x : 4.0;\n    p.p1c_moment_diagnostics = args.moment_diagnostics;', 'CLI network params')
    anchor='              << "  --clip-x FLOAT                 Enable state clipping to [-clip_x, clip_x].\\n"'
    if anchor in s:
        s=s.replace(anchor,anchor+'\n              << "  --no-clip                      Disable the normally enabled clipping.\\n"\n              << "  --moment-diagnostics            Write m1..m4 and clipping CSVs (CUDA response spectrum only).\\n"',1)
    src[p]=s

    # (C) CUDA declaration.
    p='include/thermo_cuda.hpp'; s=src[p]
    declaration='''\n// P1-C: moment and clipping diagnostics from SAME stochastic trajectories.\nvoid simulate_image_reset_sampling_diagnostics_cuda(\n    const std::vector<double>& image,\n    const ThermoNetworkParams& p,\n    const ThermoWeights& w,\n    int M,\n    std::uint64_t seed,\n    std::vector<double>& ex1,\n    std::vector<double>& ex2,\n    std::vector<double>& ex3,\n    std::vector<double>& ex4,\n    std::uint64_t& clip_hits);\n'''
    s=once(s,'} // namespace thermo',declaration+'\n} // namespace thermo','CUDA header namespace')
    src[p]=s

    # (D) CUDA cache, kernel, new diagnostic function.
    p='src/thermo_network_cuda.cu'; s=src[p]
    s=once(s,'    double* d_sum_four = nullptr;', '    double* d_sum_four = nullptr;\n    unsigned long long* d_clip_hits = nullptr; // P1C_DIAGNOSTICS_PATCH_V1', 'cache field')
    s=once(s,'    if (g_cache.d_sum_four) cudaFree(g_cache.d_sum_four);','    if (g_cache.d_sum_four) cudaFree(g_cache.d_sum_four);\n    if (g_cache.d_clip_hits) cudaFree(g_cache.d_clip_hits);','cache free')
    s=once(s,'    g_cache.d_sum_four = nullptr;', '    g_cache.d_sum_four = nullptr;\n    g_cache.d_clip_hits = nullptr;', 'cache clear')
    anchor='g_cache.d_sum_cu && g_cache.d_sum_four) return;'
    s=once(s,anchor,'g_cache.d_sum_cu && g_cache.d_sum_four && g_cache.d_clip_hits) return;','cache ready')
    s=once(s,'    cuda_check(cudaMalloc(&g_cache.d_sum_four, N_bytes), "cudaMalloc d_sum_four");',
           '    cuda_check(cudaMalloc(&g_cache.d_sum_four, N_bytes), "cudaMalloc d_sum_four");\n    cuda_check(cudaMalloc(&g_cache.d_clip_hits, sizeof(unsigned long long)), "cudaMalloc d_clip_hits");','cache alloc')
    s=once(s,'    double* __restrict__ sum_x_four) {',
           '    double* __restrict__ sum_x_four,\n    unsigned long long* __restrict__ clip_hits) {','kernel signature')
    s=once(s,'            x_next[i] = clip_dev(xn, use_clip, clip_x);',
           '            if (clip_hits && use_clip && (xn > clip_x || xn < -clip_x)) atomicAdd(clip_hits, 1ULL);\n            x_next[i] = clip_dev(xn, use_clip, clip_x);','kernel counter')
    # Change every existing kernel launch (legacy) to pass nullptr. Calls all have no nested parentheses in final argument.
    pattern=re.compile(r'(simulate_replicas_kernel<<<[^;]*?>>>\([^;]*?)(\);)',re.S)
    calls=list(pattern.finditer(s))
    if len(calls)<3: raise RuntimeError(f'Expected >=3 kernel launch sites, found {len(calls)}')
    s=pattern.sub(lambda m:m.group(1)+', nullptr'+m.group(2),s)
    # Duplicate fully operational energy function and enable cubics+clip in duplicate only.
    start=s.find('void simulate_image_reset_sampling_energy_cuda(')
    if start<0: raise RuntimeError('CUDA energy function missing')
    end=fn_end(s,start)
    original=s[start:end]
    copy=original.replace('simulate_image_reset_sampling_energy_cuda(', 'simulate_image_reset_sampling_diagnostics_cuda(',1)
    copy=once(copy,'    std::vector<double>& ex4) {',
              '    std::vector<double>& ex3,\n    std::vector<double>& ex4,\n    std::uint64_t& clip_hits) {','diag signature')
    copy=once(copy,'    cuda_check(cudaMemset(g_cache.d_sum_four, 0, static_cast<std::size_t>(N) * sizeof(double)), "cudaMemset sum_four");',
              '    cuda_check(cudaMemset(g_cache.d_sum_four, 0, static_cast<std::size_t>(N) * sizeof(double)), "cudaMemset sum_four");\n    cuda_check(cudaMemset(g_cache.d_sum_cu, 0, static_cast<std::size_t>(N) * sizeof(double)), "cudaMemset sum_cu");\n    cuda_check(cudaMemset(g_cache.d_clip_hits, 0, sizeof(unsigned long long)), "cudaMemset d_clip_hits");','diag memset')
    copy=once(copy,'g_cache.d_sum, g_cache.d_sum_sq, nullptr, g_cache.d_sum_four, nullptr);',
              'g_cache.d_sum, g_cache.d_sum_sq, g_cache.d_sum_cu, g_cache.d_sum_four, g_cache.d_clip_hits);','diag kernel args')
    copy=once(copy,'    std::vector<double> sum_four(static_cast<std::size_t>(N), 0.0);',
              '    std::vector<double> sum_four(static_cast<std::size_t>(N), 0.0);\n    std::vector<double> sum_cu(static_cast<std::size_t>(N), 0.0);','diag host buffer')
    copy=once(copy,'    cuda_check(cudaMemcpy(sum_four.data(), g_cache.d_sum_four, static_cast<std::size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy sum_four");',
              '    cuda_check(cudaMemcpy(sum_four.data(), g_cache.d_sum_four, static_cast<std::size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy sum_four");\n    cuda_check(cudaMemcpy(sum_cu.data(), g_cache.d_sum_cu, static_cast<std::size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy sum_cu");\n    unsigned long long raw_clip_hits = 0;\n    cuda_check(cudaMemcpy(&raw_clip_hits, g_cache.d_clip_hits, sizeof(raw_clip_hits), cudaMemcpyDeviceToHost), "cudaMemcpy d_clip_hits");\n    clip_hits = static_cast<std::uint64_t>(raw_clip_hits);','diag copy')
    copy=once(copy,'    ex4.assign(static_cast<std::size_t>(N), 0.0);',
              '    ex4.assign(static_cast<std::size_t>(N), 0.0);\n    ex3.assign(static_cast<std::size_t>(N), 0.0);','diag output')
    copy=once(copy,'        ex4[static_cast<std::size_t>(i)] = sum_four[static_cast<std::size_t>(i)] * invM;',
              '        ex4[static_cast<std::size_t>(i)] = sum_four[static_cast<std::size_t>(i)] * invM;\n        ex3[static_cast<std::size_t>(i)] = sum_cu[static_cast<std::size_t>(i)] * invM;', 'diag ex3')
    s=s[:end]+'\n\n'+copy+s[end:]
    src[p]=s

    # (E) response spectrum: diagnostics default off, CSVs with per-neuron moments and per-condition clipping.
    p='src/response_spectrum.cpp'; s=src[p]
    s=once(s,'    std::vector<double> features(S * static_cast<std::size_t>(Dfeat), 0.0);',
       '''    const bool p1c_diag = base_params.p1c_moment_diagnostics;\n    if (p1c_diag && backend != "cuda")\n        throw std::runtime_error("--moment-diagnostics currently supports --backend cuda only");\n    std::vector<double> p1c_ex3(p1c_diag ? S * static_cast<std::size_t>(R*C*N) : 0, 0.0);\n    std::vector<double> p1c_clip(p1c_diag ? S * static_cast<std::size_t>(R*C) : 0, 0.0);\n    std::vector<double> features(S * static_cast<std::size_t>(Dfeat), 0.0);''', 'response allocation')
    s=once(s,'                std::vector<double> ex1, ex2, ex4;',
       '                std::vector<double> ex1, ex2, ex3, ex4;\n                std::uint64_t p1c_hits = 0;', 'response locals')
    target='''                if (backend == "cuda") {\n                    simulate_image_reset_sampling_energy_cuda(ds.images[idx], p, reservoirs[static_cast<std::size_t>(r)], M, local_seed, ex1, ex2, ex4);\n                } else {'''
    replacement='''                if (backend == "cuda") {\n                    if (p1c_diag) {\n                        simulate_image_reset_sampling_diagnostics_cuda(ds.images[idx], p, reservoirs[static_cast<std::size_t>(r)], M, local_seed, ex1, ex2, ex3, ex4, p1c_hits);\n                    } else {\n                        simulate_image_reset_sampling_energy_cuda(ds.images[idx], p, reservoirs[static_cast<std::size_t>(r)], M, local_seed, ex1, ex2, ex4);\n                    }\n                } else {'''
    s=once(s,target,replacement,'response kernel dispatch')
    s=once(s,'                ++block;\n            }\n        }\n        flags[idx] = 1;',
       '''                if (p1c_diag) {\n                    const std::size_t p3 = (idx * static_cast<std::size_t>(R*C) + static_cast<std::size_t>(block)) * static_cast<std::size_t>(N);\n                    for (int d = 0; d < N; ++d) p1c_ex3[p3 + static_cast<std::size_t>(d)] = ex3[static_cast<std::size_t>(d)];\n                    p1c_clip[idx * static_cast<std::size_t>(R*C) + static_cast<std::size_t>(block)] = static_cast<double>(p1c_hits);\n                }\n                ++block;\n            }\n        }\n        flags[idx] = 1;''','response loop append')
    s=once(s,'    reduce_sum_double_vector_to_root_local(features, mpi_rank, mpi_size);',
       '''    reduce_sum_double_vector_to_root_local(features, mpi_rank, mpi_size);\n    if (p1c_diag) {\n        reduce_sum_double_vector_to_root_local(p1c_ex3, mpi_rank, mpi_size);\n        // Counts are exactly representable in double for this study (<= 2^53).\n        reduce_sum_double_vector_to_root_local(p1c_clip, mpi_rank, mpi_size);\n    }''','response MPI')
    anchor='''        CsvWriter summary(out_dir / "response_spectrum_summary.csv");'''
    addition='''        if (p1c_diag) {\n            std::ofstream mo(out_dir / "moment_diagnostics.csv");\n            std::ofstream co(out_dir / "clipping_diagnostics.csv");\n            if (!mo || !co) throw std::runtime_error("Cannot open P1-C diagnostic CSVs");\n            mo << std::setprecision(17);\n            co << std::setprecision(17);\n            mo << "index,label,reservoir,condition,neuron,m1,m2,m3,m4,variance,kappa3,kappa4,R4\\n";\n            co << "index,reservoir,condition,J4,kBT,clip_enabled,clip_x,clip_hits,total_updates,clip_fraction\\n";\n            for (std::size_t idx = 0; idx < S; ++idx) {\n                for (int r = 0; r < R; ++r) {\n                    for (int c = 0; c < C; ++c) {\n                        const int block = r*C+c;\n                        const std::size_t fbase = idx*static_cast<std::size_t>(Dfeat) + static_cast<std::size_t>(block)*static_cast<std::size_t>(block_dim);\n                        const std::size_t tbase = (idx*static_cast<std::size_t>(R*C)+static_cast<std::size_t>(block))*static_cast<std::size_t>(N);\n                        const double hits = p1c_clip[idx*static_cast<std::size_t>(R*C)+static_cast<std::size_t>(block)];\n                        ThermoNetworkParams p_count = base_params;\n                        p_count.tf = conditions[static_cast<std::size_t>(c)].tf;\n                        const double total = static_cast<double>(M)*static_cast<double>(N)*static_cast<double>(p_count.nt());\n                        co << idx << ',' << r << ',' << c << ',' << conditions[static_cast<std::size_t>(c)].J4 << ','\n                           << conditions[static_cast<std::size_t>(c)].kBT << ',' << (base_params.use_clip?1:0) << ',' << base_params.clip_x << ','\n                           << static_cast<unsigned long long>(hits) << ',' << static_cast<unsigned long long>(total) << ',' << hits/total << '\\n';\n                        for (int d = 0; d < N; ++d) {\n                            const std::size_t di = static_cast<std::size_t>(d);\n                            const double m1=features[fbase+di];\n                            const double m2=features[fbase+static_cast<std::size_t>(N)+di];\n                            const double m3=p1c_ex3[tbase+di];\n                            const double m4=features[fbase+2*static_cast<std::size_t>(N)+di];\n                            const double v=m2-m1*m1;\n                            const double k3=m3-3*m2*m1+2*m1*m1*m1;\n                            const double k4=m4-4*m3*m1-3*m2*m2+12*m2*m1*m1-6*m1*m1*m1*m1;\n                            const double r4=m4-(m1*m1*m1*m1+6*m1*m1*v+3*v*v);\n                            mo << idx << ',' << static_cast<int>(ds.labels[idx]) << ',' << r << ',' << c << ',' << d << ','\n                               << m1 << ',' << m2 << ',' << m3 << ',' << m4 << ',' << v << ',' << k3 << ',' << k4 << ',' << r4 << '\\n';\n                        }\n                    }\n                }\n            }\n        }\n\n'''
    s=once(s,anchor,addition+anchor,'response CSV')
    src[p]=s

except Exception as exc:
    sys.exit('NOT PATCHED: '+str(exc))

# All edits in memory validated first. Commit with rollback on I/O exception.
backup=ROOT/'backups'/('p1c_auto_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
backup.mkdir(parents=True,exist_ok=False)
for p in PATHS:
    dest=backup/p; dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(ROOT/p,dest)
try:
    for p in PATHS: (ROOT/p).write_text(src[p])
except Exception:
    for p in PATHS: shutil.copy2(backup/p, ROOT/p)
    raise
print('PATCHED P1-C:',', '.join(PATHS))
print('BACKUP:',backup)
print('Run separate CMake build then smoke test; do not overwrite old build_cuda.')
