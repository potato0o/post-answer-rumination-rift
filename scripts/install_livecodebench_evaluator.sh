#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RIFT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
LCB_SOURCE_DIR="${LCB_SOURCE_DIR:-${RIFT_DIR}/.deps/LiveCodeBench}"
LCB_REPO_URL="${LCB_REPO_URL:-https://github.com/LiveCodeBench/LiveCodeBench.git}"
LCB_COMMIT="${LCB_COMMIT:-28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24}"

PYTHON_BIN="${PYTHON_BIN:-${PYTHON:-python3}}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  PYTHON_BIN="python3"
fi

"${PYTHON_BIN}" - <<'PY'
import importlib.util
import sys

if sys.version_info < (3, 10):
    raise SystemExit(
        "LiveCodeBench evaluator install requires Python >= 3.10. "
        "Activate a compatible Python environment first."
    )
missing = [
    name
    for name in ("numpy", "tqdm")
    if importlib.util.find_spec(name) is None
]
if missing:
    raise SystemExit(
        "Missing evaluator dependencies: {}. "
        "Install requirements.txt first.".format(", ".join(missing))
    )
print("Using Python {}.{}.{} at {}".format(*sys.version_info[:3], sys.executable))
PY

if [[ -d "${LCB_SOURCE_DIR}/.git" ]]; then
  git -C "${LCB_SOURCE_DIR}" remote set-url origin "${LCB_REPO_URL}"
else
  mkdir -p "$(dirname "${LCB_SOURCE_DIR}")"
  rm -rf "${LCB_SOURCE_DIR}"
  mkdir -p "${LCB_SOURCE_DIR}"
  git -C "${LCB_SOURCE_DIR}" init -q
  git -C "${LCB_SOURCE_DIR}" remote add origin "${LCB_REPO_URL}"
fi
git -C "${LCB_SOURCE_DIR}" fetch --depth 1 origin "${LCB_COMMIT}"
git -C "${LCB_SOURCE_DIR}" checkout --detach -q FETCH_HEAD

"${PYTHON_BIN}" - "${LCB_SOURCE_DIR}" <<'PY'
import site
import sys
from pathlib import Path

source_dir = Path(sys.argv[1]).resolve()
if not (source_dir / "lcb_runner" / "evaluation").is_dir():
    raise SystemExit(
        "LiveCodeBench checkout at {} does not contain lcb_runner/evaluation.".format(
            source_dir
        )
    )

site_dirs = site.getsitepackages()
if not site_dirs:
    raise SystemExit("Could not determine site-packages for {}".format(sys.executable))

site_dir = Path(site_dirs[0])
site_dir.mkdir(parents=True, exist_ok=True)
pth_path = site_dir / "rift_livecodebench_source.pth"
pth_path.write_text(str(source_dir) + "\n", encoding="utf-8")
print("Registered LiveCodeBench source checkout via {}".format(pth_path))
PY

"${PYTHON_BIN}" - <<'PY'
from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics

print("LiveCodeBench evaluator import OK: {}".format(codegen_metrics.__name__))
PY
