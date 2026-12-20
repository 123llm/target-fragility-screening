#!/usr/bin/env bash
# Build the English JRS manuscript and its separate supplement (cross-referenced with xr-hyper).
# Order: supplement, main, bibtex both, supplement, main, main.  Usage: bash scripts/rev/build_jrs_en.sh
set -e
cd "$(dirname "$0")/../../paper_jrs"
P="pdflatex -interaction=nonstopmode -halt-on-error"
$P supplement.tex >/dev/null || { tail -30 supplement.log; exit 1; }
$P main.tex >/dev/null || { tail -30 main.log; exit 1; }
bibtex main >/dev/null || true
bibtex supplement >/dev/null || true
$P supplement.tex >/dev/null
$P main.tex >/dev/null
$P supplement.tex >/dev/null
$P main.tex >/dev/null
for f in main supplement; do
  echo "== $f: $(grep -c 'undefined' $f.log) undefined, $(grep -c 'Overfull' $f.log) overfull, pages $(grep -o 'Output written on .*(\([0-9]*\) pages' $f.log | grep -o '([0-9]*' | tr -d '(')"
  grep -n "undefined\|Overfull" $f.log | head -15
  grep -n "Warning--\|^Error" $f.blg | head -10
done
