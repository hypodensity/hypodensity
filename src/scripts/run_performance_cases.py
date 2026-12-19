from dataclasses import dataclass
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional
import datargs
from datargs import parse

from ncct_utils._version import __version__


# Run the test cases either from a built wheel (installed into a throwaway venv)
# or, if no wheel is given, with the run_rncct of the environment running this script.
@dataclass
class Config:
    test_case_folder: str = datargs.arg(
        help="Folder containing the test cases", metavar="path"
    )
    output_folder_parent: str = datargs.arg(
        help="Parent folder for the outputs", metavar="path"
    )
    version: Optional[str] = datargs.arg(
        default=None,
        help=(
            "Optionally provide a version. Defaults to the wheel's version with "
            "--wheel, otherwise to the git tag."
        ),
        metavar="str",
    )
    label: Optional[str] = datargs.arg(
        default=None,
        help=(
            "Optional label prefixed to the version in the run folder name: "
            "<label>_<version>. The comparison viewer still reads the version."
        ),
        metavar="str",
    )
    case_regex: Optional[str] = datargs.arg(
        default=None,
        help="Optional regex filter for case IDs (or filenames) to run.",
        metavar="regex",
    )
    wheel: Optional[str] = datargs.arg(
        default=None,
        help=(
            "Path to a hypodensity wheel. It is installed into a temporary venv "
            "and that venv's run_rncct is used instead of the current environment."
        ),
        metavar="path",
    )


def _venv_bin(venv_path: Path, name: str) -> Path:
    if sys.platform == "win32":
        return venv_path / "Scripts" / f"{name}.exe"
    return venv_path / "bin" / name


REPO_ROOT = Path(__file__).resolve().parents[2]


def _locked_constraints(target: Path) -> Path | None:
    """Write this checkout's uv.lock as pip constraints, so the wheel's venv gets the
    tested dependency versions (an unpinned install can pull e.g. a torch that
    breaks monai). None when not run from a checkout with uv.lock."""
    if not (REPO_ROOT / "uv.lock").is_file():
        return None
    subprocess.run(
        [
            "uv",
            "export",
            "--quiet",
            "--frozen",
            "--no-hashes",
            "--no-dev",
            "--no-emit-project",
            "--output-file",
            str(target),
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    return target


@contextmanager
def wheel_environment(wheel_path: Path) -> Iterator[tuple[Path, str]]:
    """Install the wheel into a temporary venv, with dependency versions from this
    checkout's uv.lock; yield (run_rncct path, version)."""
    if not wheel_path.is_file():
        raise FileNotFoundError(f"Wheel not found: {wheel_path}")
    if shutil.which("uv") is None:
        raise RuntimeError("uv is required to install the wheel but is not on PATH")

    with tempfile.TemporaryDirectory(prefix="rncct_wheel_") as tmp_dir:
        venv_path = Path(tmp_dir) / "venv"
        venv_python = _venv_bin(venv_path, "python")
        print(f"Installing {wheel_path.name} into {venv_path}")
        subprocess.run(["uv", "venv", "--quiet", str(venv_path)], check=True)
        install = ["uv", "pip", "install", "--python", str(venv_python)]
        constraints = _locked_constraints(Path(tmp_dir) / "constraints.txt")
        if constraints is not None:
            print(f"Pinning dependencies to {REPO_ROOT / 'uv.lock'}")
            install += ["--constraint", str(constraints)]
        else:
            print("No uv.lock found: dependencies are not pinned")
        subprocess.run([*install, str(wheel_path)], check=True)
        version = subprocess.run(
            [
                str(venv_python),
                "-c",
                "import importlib.metadata as m; print(m.version('hypodensity'))",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        yield _venv_bin(venv_path, "run_rncct"), version


def current_environment_run_rncct() -> Path:
    """run_rncct installed alongside the interpreter running this script."""
    candidate = _venv_bin(Path(sys.executable).parent.parent, "run_rncct")
    if candidate.exists():
        return candidate
    found = shutil.which("run_rncct")
    if found is None:
        raise RuntimeError("run_rncct not found in the current environment")
    return Path(found)


def run_folder_name(version: str, label: str | None) -> str:
    return f"{label}_{version}" if label else version


def run(config: Config) -> None:
    if config.wheel:
        with wheel_environment(Path(config.wheel).resolve()) as (run_rncct, version):
            name = run_folder_name(config.version or version, config.label)
            _run_cases(config, run_rncct, name)
    else:
        name = run_folder_name(config.version or __version__, config.label)
        _run_cases(config, current_environment_run_rncct(), name)


def _run_cases(config: Config, run_rncct: Path, version: str) -> None:
    test_case_folder = Path(config.test_case_folder)
    output_folder_parent = Path(config.output_folder_parent)
    case_pattern = None
    if config.case_regex:
        case_pattern = re.compile(config.case_regex)

    test_case_ids = sorted(os.listdir(test_case_folder))
    if case_pattern is not None:
        test_case_ids = [cid for cid in test_case_ids if case_pattern.search(cid)]

    print(f"Running rNCCT on {len(test_case_ids)} test cases in version {version}")
    print(f"Using {run_rncct}")

    failed: list[str] = []
    for case_id in test_case_ids:
        case_path = test_case_folder / case_id
        if not case_path.is_dir():
            continue
        output_path = output_folder_parent / version / case_id
        # a case is done once its summary is written; failed or interrupted cases
        # are re-run (with --caching, finished stages are reused)
        if (output_path / "processing_summary.json").exists():
            continue

        output_path.mkdir(parents=True, exist_ok=True)

        if len(glob.glob(str(case_path / "*.nii"))) == 1:
            case_path = Path(glob.glob(str(case_path / "*.nii"))[0])
        elif len(glob.glob(str(case_path / "*.nii.gz"))) == 1:
            case_path = Path(glob.glob(str(case_path / "*.nii.gz"))[0])
        # now run the rncct process

        result = subprocess.run(
            [
                str(run_rncct),
                "--input",
                str(case_path),
                "--output",
                str(output_path),
                "--thin2thick",
                "--caching",
                "--debug",
            ]
        )

        if result.returncode != 0:
            failed.append(case_id)
            print(f"FAILED rNCCT for case {case_id} (exit code {result.returncode})")
        else:
            print(f"Completed rNCCT for case {case_id} in version {version}")

    if failed:
        print(f"{len(failed)} case(s) failed: {', '.join(failed)}")
        sys.exit(1)


def main() -> None:
    config = parse(Config)
    run(config)


if __name__ == "__main__":
    main()
