"""Run the offline suite from a temporary checkout containing only its source inputs."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from run_all import HERE, INPUTS, LOCK_PATH, OFFLINE_FILES, PKG_ROOT, PYPROJECT_PATH


def main():
    with tempfile.TemporaryDirectory(prefix="ca-src-") as directory:
        root = Path(directory)
        package = PKG_ROOT / "certalpha"
        for source in package.rglob("*.py"):
            target = root / source.relative_to(PKG_ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

        inputs = [HERE / "run_all.py", LOCK_PATH, PYPROJECT_PATH, *INPUTS.values()]
        for name in OFFLINE_FILES:
            inputs.append(HERE / name.split("::", 1)[0])
        for source in inputs:
            target = root / source.relative_to(PKG_ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

        env = dict(os.environ, PYTHONPATH=str(root), PYTHONNOUSERSITE="1",
                   PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONUTF8="1")
        env.pop("CERTALPHA_COST_HISTORY_DIR", None)
        return subprocess.run([sys.executable, "tests/run_all.py", "--suite", "offline"],
                              cwd=root, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
