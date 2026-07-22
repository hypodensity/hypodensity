#!/usr/bin/env python3

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the project, run performance cases, and summarize against a "
            "reference run."
        )
    )
    parser.add_argument(
        "--repo-root",
        required=True,
        help="Absolute or relative path to the repository root.",
    )
    parser.add_argument(
        "--test-case-parent-folder",
        required=True,
        help="Folder containing per-case inputs for run_performance_cases.",
    )
    parser.add_argument(
        "--reference-result-folder",
        required=True,
        help="Existing run folder to compare against, e.g. /runs/<old_version>.",
    )
    parser.add_argument(
        "--case-regex",
        default=None,
        help="Optional regex filter for case IDs (or filenames) to run.",
    )
    parser.add_argument(
        "--execution-env",
        choices=["wheel", "source"],
        default="wheel",
        help=(
            "Execution environment for performance run. 'wheel' builds and installs "
            "the wheel in an isolated venv (default). 'source' runs from repo env."
        ),
    )
    return parser.parse_args()


def run_cmd(cmd: list[str], cwd: Path | None = None) -> str:
    command = " ".join(cmd)
    print(f"Running command: {command}")
    result = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        check=True,
        text=True,
        capture_output=True,
    )
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    return result.stdout.strip()


def ensure_clean_repo(repo_root: Path) -> None:
    try:
        run_cmd(["git", "rev-parse", "--is-inside-work-tree"], cwd=repo_root)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"repo_root is not a git repository: {repo_root}") from exc

    status = run_cmd(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=repo_root,
    )
    if status:
        raise RuntimeError(
            "repository has uncommitted tracked changes. "
            "Commit or stash changes before running performance characterization."
        )


def find_latest_wheel(dist_dir: Path) -> Path:
    wheels = sorted(dist_dir.glob("hypodensity-*.whl"), key=lambda p: p.stat().st_mtime)
    if not wheels:
        raise RuntimeError(f"No wheel found in {dist_dir}. Expected hypodensity-*.whl")
    return wheels[-1]


def main() -> int:
    args = parse_args()

    repo_root = Path(args.repo_root).resolve()
    test_case_folder = Path(args.test_case_parent_folder).resolve()
    reference_folder = Path(args.reference_result_folder).resolve()

    if not repo_root.is_dir():
        print(f"Error: repo_root does not exist: {repo_root}", file=sys.stderr)
        return 1
    if not test_case_folder.is_dir():
        print(
            f"Error: test_case_parent_folder does not exist: {test_case_folder}",
            file=sys.stderr,
        )
        return 1
    if not reference_folder.is_dir():
        print(
            f"Error: reference_result_folder does not exist: {reference_folder}",
            file=sys.stderr,
        )
        return 1

    if shutil.which("uv") is None:
        print("Error: uv is not available in PATH.", file=sys.stderr)
        return 1

    try:
        ensure_clean_repo(repo_root)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    output_parent = reference_folder.parent

    print("[1/4] Building package")
    run_cmd(["uv", "build"], cwd=repo_root)

    dist_dir = repo_root / "dist"

    print("[2/4] Preparing execution environment")
    if args.execution_env == "source":
        bench_version = run_cmd(
            [
                "uv",
                "run",
                "python",
                "-c",
                "from ncct_utils._version import __version__; print(__version__)",
            ],
            cwd=repo_root,
        )
        run_prefix = ["uv", "run", "python", "-m"]
    else:
        wheel_path = find_latest_wheel(dist_dir)
        with tempfile.TemporaryDirectory(prefix="hypodensity_perf_") as tmp_dir:
            venv_path = Path(tmp_dir) / "venv"
            venv_python = venv_path / "bin" / "python"

            run_cmd(["uv", "venv", str(venv_path)], cwd=repo_root)
            run_cmd(
                ["uv", "pip", "install", "--python", str(venv_python), str(wheel_path)],
                cwd=repo_root,
            )
            bench_version = run_cmd(
                [
                    str(venv_python),
                    "-c",
                    "import importlib.metadata as m; print(m.version('hypodensity'))",
                ],
                cwd=repo_root,
            )

            new_run_folder = output_parent / bench_version
            if new_run_folder.exists():
                print(
                    f"Error: target run folder already exists: {new_run_folder}",
                    file=sys.stderr,
                )
                print(
                    "Remove it or provide a reference folder with a different parent/output namespace.",
                    file=sys.stderr,
                )
                return 1

            print("[3/4] Running performance cases")
            cmd = [
                str(venv_python),
                "-m",
                "scripts.run_performance_cases",
                "--test_case_folder",
                str(test_case_folder),
                "--output_folder_parent",
                str(output_parent),
                "--version",
                bench_version,
            ]
            if args.case_regex:
                cmd += ["--case_regex", args.case_regex]
            print(f"Running command: {' '.join(cmd)}")
            run_cmd(cmd, cwd=repo_root)

            print("[4/4] Summarizing against reference")
            run_cmd(
                [
                    str(venv_python),
                    "-m",
                    "scripts.summarize_performance",
                    "--output_folder",
                    str(output_parent),
                    "--folder_a",
                    str(reference_folder),
                    "--folder_b",
                    str(new_run_folder),
                ],
                cwd=repo_root,
            )

            print("\nPerformance characterization complete.")
            print(f"Reference: {reference_folder}")
            print(f"Current:   {new_run_folder}")
            print(f"Summary image written under: {output_parent}")
            return 0

    new_run_folder = output_parent / bench_version
    if new_run_folder.exists():
        print(
            f"Error: target run folder already exists: {new_run_folder}",
            file=sys.stderr,
        )
        print(
            "Remove it or provide a reference folder with a different parent/output namespace.",
            file=sys.stderr,
        )
        return 1

    print("[3/4] Running performance cases")
    cmd = [
        *run_prefix,
        "scripts.run_performance_cases",
        "--test_case_folder",
        str(test_case_folder),
        "--output_folder_parent",
        str(output_parent),
        "--version",
        bench_version,
    ]
    if args.case_regex:
        cmd += ["--case_regex", args.case_regex]
    print(f"Running command: {' '.join(cmd)}")
    run_cmd(
        cmd,
        cwd=repo_root,
    )

    print("[4/4] Summarizing against reference")
    run_cmd(
        [
            *run_prefix,
            "scripts.summarize_performance",
            "--output_folder",
            str(output_parent),
            "--folder_a",
            str(reference_folder),
            "--folder_b",
            str(new_run_folder),
        ],
        cwd=repo_root,
    )

    print("\nPerformance characterization complete.")
    print(f"Reference: {reference_folder}")
    print(f"Current:   {new_run_folder}")
    print(f"Summary image written under: {output_parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
