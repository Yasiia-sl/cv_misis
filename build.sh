#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if command -v tectonic >/dev/null; then
  tectonic article.tex
else
  xelatex -interaction=nonstopmode -halt-on-error article.tex
  xelatex -interaction=nonstopmode -halt-on-error article.tex
fi
