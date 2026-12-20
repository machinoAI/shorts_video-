"""
CI runs `python3 pipeline/daily_shorts_daemon.py`, which puts pipeline/ first on sys.path.
A file there named like a real module (pipeline/packaging.py did this) then replaces it for
every library: matplotlib's `from packaging.version import ...` broke the daily run.
This guards every file in the folders that are run as scripts.
"""

import glob
import importlib.util
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT_DIRS = ("pipeline", "scripts")


def _outside_repo_path():
    return [p for p in sys.path if p and not os.path.abspath(p).startswith(ROOT)]


def test_no_file_in_script_folders_shadows_a_real_module():
    clashes = []
    saved = list(sys.path)
    try:
        sys.path[:] = _outside_repo_path()
        for d in SCRIPT_DIRS:
            for f in glob.glob(os.path.join(ROOT, d, "*.py")):
                name = os.path.basename(f)[:-3]
                if name == "__init__":
                    continue
                if name in sys.stdlib_module_names:
                    clashes.append(f"{d}/{name}.py shadows the standard library module '{name}'")
                    continue
                try:
                    spec = importlib.util.find_spec(name)
                except (ImportError, ValueError):
                    spec = None
                if spec is not None:
                    clashes.append(f"{d}/{name}.py shadows the installed module '{name}' ({spec.origin})")
    finally:
        sys.path[:] = saved
    assert not clashes, "\n".join(clashes)


def test_matplotlib_imports_with_pipeline_first_on_path():
    """The exact situation of `python3 pipeline/daily_shorts_daemon.py`."""
    code = "import sys; sys.path.insert(0, 'pipeline'); import matplotlib.pyplot"
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120,
                       env={**os.environ, "MPLBACKEND": "Agg"})
    assert r.returncode == 0, r.stderr[-800:]
