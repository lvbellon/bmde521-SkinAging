#!/usr/bin/env bash
# Install the three integration tools that are not on PyPI as working packages:
# scCobra, scGALA (McGill Ding lab, non-commercial licence) and CellANOVA.
# They are pure Python: we clone them and add their folders to the Python path
# with a .pth file (their own install files fail to build or are missing).
# Usage: bash scripts/install_tools.sh [TOOLS_DIR]   (default: ~/bmde521_tools)
# Works locally (Git Bash) and on Colab.
set -euo pipefail
TOOLS_DIR="${1:-$HOME/bmde521_tools}"
PY="${PYTHON:-python}"
mkdir -p "$TOOLS_DIR"
clone() {  # repo, commit
  local name; name="$(basename "$1")"
  [ -d "$TOOLS_DIR/$name" ] || git clone -q "https://github.com/$1.git" "$TOOLS_DIR/$name"
  git -C "$TOOLS_DIR/$name" checkout -q "$2"
}
clone mcgilldinglab/scCobra 1ddd6a653c06798ff74b1f2cfea47a3fa622b499
clone mcgilldinglab/scGALA  7a9e01f4671627cade76cfeab74b79c3974d8087
# CellANOVA: only its 3 code files (the repository holds 4.5 GB of example data;
# the PyPI release is older than this commit)
CNOVA="$TOOLS_DIR/cellanova/cellanova"
mkdir -p "$CNOVA"
for f in __init__.py model.py utils.py; do
  [ -f "$CNOVA/$f" ] || curl -fsSL -o "$CNOVA/$f"     "https://raw.githubusercontent.com/Janezjz/cellanova/01ff1eb8ba21debcdae41b138883f06aa7cfac75/cellanova/$f"
done
"$PY" -m pip install -q torch_optimizer torch_geometric POT statsmodels
SITE="$("$PY" -c 'import site; print(site.getsitepackages()[-1])')"
printf '%s\n' "$TOOLS_DIR/scCobra" "$TOOLS_DIR/scGALA" "$TOOLS_DIR/cellanova" > "$SITE/bmde521_tools.pth"
"$PY" -c "import scCobra, scGALA, cellanova; print('scCobra, scGALA, CellANOVA import OK')"
