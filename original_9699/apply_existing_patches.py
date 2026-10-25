#!/usr/bin/env python3
"""Apply the small in-place fixes required by the paper-v2 replacement files.

Run from the repository root after copying this package over the repository:
    python apply_existing_patches.py --repo .

The script is intentionally conservative: every edit requires an exact source
pattern and aborts instead of silently producing a partial patch.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def replace_once(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    # Check the replacement first because many insertions intentionally keep
    # the original line as a prefix of the new block.
    if new in text:
        print(f"[already applied] {path}")
        return
    count = text.count(old)
    if count == 0:
        raise RuntimeError(f"Expected patch pattern was not found in {path}:\n{old}")
    if count != 1:
        raise RuntimeError(f"Patch pattern occurs {count} times in {path}; refusing ambiguous edit")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[patched] {path}")


def replace_cpp_function(path: Path, function_name: str, replacement: str) -> None:
    """Replace one complete C++ void function using a brace-aware scanner."""
    text = path.read_text(encoding="utf-8")
    marker = f"PAPER_V2_UNIFIED_{function_name}"
    if marker in text:
        print(f"[already applied] {path}: {function_name}")
        return

    signature = f"void {function_name}("
    start = text.find(signature)
    if start < 0:
        raise RuntimeError(f"Cannot find {signature!r} in {path}")
    if text.find(signature, start + 1) >= 0:
        raise RuntimeError(f"Found multiple definitions of {function_name} in {path}")

    body_start = text.find("{", start)
    if body_start < 0:
        raise RuntimeError(f"Cannot find opening brace for {function_name} in {path}")

    depth = 0
    i = body_start
    state = "code"
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""

        if state == "code":
            if ch == "/" and nxt == "/":
                state = "line_comment"
                i += 2
                continue
            if ch == "/" and nxt == "*":
                state = "block_comment"
                i += 2
                continue
            if ch == '"':
                state = "string"
                i += 1
                continue
            if ch == "'":
                state = "char"
                i += 1
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    while end < len(text) and text[end] in " \t":
                        end += 1
                    if end < len(text) and text[end] == "\r":
                        end += 1
                    if end < len(text) and text[end] == "\n":
                        end += 1
                    new_text = text[:start] + replacement.rstrip() + "\n\n" + text[end:]
                    path.write_text(new_text, encoding="utf-8")
                    print(f"[patched] {path}: {function_name}")
                    return
        elif state == "line_comment":
            if ch == "\n":
                state = "code"
        elif state == "block_comment":
            if ch == "*" and nxt == "/":
                state = "code"
                i += 2
                continue
        elif state in {"string", "char"}:
            if ch == "\\":
                i += 2
                continue
            if (state == "string" and ch == '"') or (state == "char" and ch == "'"):
                state = "code"
        i += 1

    raise RuntimeError(f"Unbalanced braces while replacing {function_name} in {path}")


def patch_main(path: Path) -> None:
    replace_once(
        path,
        '    std::string backend = "cpu"; // cpu | cuda\n',
        '    std::string backend = "cpu"; // cpu | cuda\n'
        '    std::string boundary = "none"; // none | hard-clip\n',
    )
    replace_once(
        path,
        '              << "  --clip-x FLOAT                 Enable state clipping to [-clip_x, clip_x].\\n"\n',
        '              << "  --boundary none|hard-clip      Explicit state-boundary policy.\\n"\n'
        '              << "  --clip-x FLOAT                 Hard-clip threshold; legacy use also enables clipping.\\n"\n',
    )
    replace_once(
        path,
        '        else if (key == "--backend") a.backend = need("--backend");\n',
        '        else if (key == "--backend") a.backend = need("--backend");\n'
        '        else if (key == "--boundary") a.boundary = need("--boundary");\n',
    )
    replace_once(
        path,
        '    p.use_clip = true;\n    p.clip_x = args.use_clip ? args.clip_x : 4.0;\n',
        '    if (args.boundary == "none") {\n'
        '        p.use_clip = false;\n'
        '    } else if (args.boundary == "hard-clip") {\n'
        '        p.use_clip = true;\n'
        '    } else {\n'
        '        throw std::runtime_error("--boundary must be none or hard-clip");\n'
        '    }\n'
        '    // Backward compatibility: explicitly passing --clip-x implies hard clipping.\n'
        '    if (args.use_clip) p.use_clip = true;\n'
        '    p.clip_x = args.clip_x;\n',
    )
    replace_once(
        path,
        '    std::filesystem::create_directories(args.out_dir);\n    const auto I_values = linspace(args.I_min, args.I_max, args.num_inputs);\n    SingleNeuronParams p_quad;\n',
        '    std::filesystem::create_directories(args.out_dir);\n'
        '    if (args.boundary != "none" && args.boundary != "hard-clip") {\n'
        '        throw std::runtime_error("--boundary must be none or hard-clip");\n'
        '    }\n'
        '    const bool boundary_clip = (args.boundary == "hard-clip") || args.use_clip;\n'
        '    const auto I_values = linspace(args.I_min, args.I_max, args.num_inputs);\n'
        '    SingleNeuronParams p_quad;\n',
    )
    replace_once(
        path,
        'p_quad.use_clip = args.use_clip; p_quad.clip_x = args.clip_x;',
        'p_quad.use_clip = boundary_clip; p_quad.clip_x = args.clip_x;',
    )
    replace_once(
        path,
        'p_quart.use_clip = args.use_clip; p_quart.clip_x = args.clip_x;',
        'p_quart.use_clip = boundary_clip; p_quart.clip_x = args.clip_x;',
    )


def patch_legacy_cpu_moment_wrappers(path: Path) -> None:
    replace_once(
        path,
        '#include "thermo_network.hpp"\n',
        '#include "thermo_network.hpp"\n#include "moment_statistics.hpp"\n',
    )

    replace_cpp_function(
        path,
        "simulate_image_reset_sampling",
        r'''void simulate_image_reset_sampling(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& mean_x) {

    // PAPER_V2_UNIFIED_simulate_image_reset_sampling
    const MomentStatistics stats = simulate_moment_statistics_cpu(image, p, w, M, seed);
    mean_x = stats.ex1;
}''',
    )

    replace_cpp_function(
        path,
        "simulate_image_reset_sampling_moments",
        r'''void simulate_image_reset_sampling_moments(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& mean_x,
    std::vector<double>& var_x) {

    // PAPER_V2_UNIFIED_simulate_image_reset_sampling_moments
    const MomentStatistics stats = simulate_moment_statistics_cpu(image, p, w, M, seed);
    mean_x = stats.ex1;
    var_x.assign(stats.ex1.size(), 0.0);
    for (std::size_t i = 0; i < stats.ex1.size(); ++i) {
        var_x[i] = std::max(0.0, stats.ex2[i] - stats.ex1[i] * stats.ex1[i]);
    }
}''',
    )

    replace_cpp_function(
        path,
        "simulate_image_reset_sampling_moments3",
        r'''void simulate_image_reset_sampling_moments3(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& mean_x,
    std::vector<double>& var_x,
    std::vector<double>& mu3_x) {

    // PAPER_V2_UNIFIED_simulate_image_reset_sampling_moments3
    const MomentStatistics stats = simulate_moment_statistics_cpu(image, p, w, M, seed);
    mean_x = stats.ex1;
    var_x.assign(stats.ex1.size(), 0.0);
    mu3_x.assign(stats.ex1.size(), 0.0);
    for (std::size_t i = 0; i < stats.ex1.size(); ++i) {
        const double mean = stats.ex1[i];
        var_x[i] = std::max(0.0, stats.ex2[i] - mean * mean);
        mu3_x[i] = stats.ex3[i] - 3.0 * mean * stats.ex2[i] + 2.0 * mean * mean * mean;
    }
}''',
    )

    replace_cpp_function(
        path,
        "simulate_image_reset_sampling_energy",
        r'''void simulate_image_reset_sampling_energy(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& ex1,
    std::vector<double>& ex2,
    std::vector<double>& ex4) {

    // PAPER_V2_UNIFIED_simulate_image_reset_sampling_energy
    const MomentStatistics stats = simulate_moment_statistics_cpu(image, p, w, M, seed);
    ex1 = stats.ex1;
    ex2 = stats.ex2;
    ex4 = stats.ex4;
}''',
    )


def patch_readout(path: Path) -> None:
    replace_once(
        path,
        '    model.feature_std.assign(static_cast<std::size_t>(D), 1.0);\n',
        '    model.feature_std.assign(static_cast<std::size_t>(D), 0.0);\n',
    )


def patch_gitignore(path: Path) -> None:
    marker = "# Paper-v2 generated artifacts"
    block = """
# Paper-v2 generated artifacts
.paper_v2_backup/
paper_v2_results/
data/paper_v2/
artifacts/training/
artifacts/weights/*.bin
artifacts/weights_metadata.json
artifacts/*_weights_metadata.json
artifacts/features/
artifacts/readouts/*.csv
artifacts/predictions/*.csv
artifacts/fusion/
artifacts/test_matrix/
artifacts/locked_hyperparameters.json
artifacts/TEST*_EVALUATED.json
artifacts/MULTISEED_TEST_EVALUATED.json
"""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if marker not in text:
        if text and not text.endswith("\n"):
            text += "\n"
        path.write_text(text + block.lstrip("\n"), encoding="utf-8")
        print(f"[patched] {path}")
    else:
        print(f"[already applied] {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.repo.resolve()

    patch_main(root / "src" / "main.cpp")
    patch_legacy_cpu_moment_wrappers(root / "src" / "thermo_network.cpp")
    patch_readout(root / "src" / "readout_trainer.cpp")
    patch_gitignore(root / ".gitignore")
    print("All paper-v2 compatibility patches were applied successfully.")


if __name__ == "__main__":
    main()
