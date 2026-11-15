#!/bin/sh
# Build paper/paper.pdf reproducibly and without time-zone or path hints in the PDF metadata (REV-031).
set -e
cd "$(dirname "$0")/../paper"
export TZ=UTC SOURCE_DATE_EPOCH=$(git log -1 --format=%ct 2>/dev/null || echo 0) FORCE_SOURCE_DATE=1
rm -f paper.aux paper.bbl paper.blg
pdflatex -interaction=nonstopmode paper.tex >/dev/null
bibtex paper >/dev/null
pdflatex -interaction=nonstopmode paper.tex >/dev/null
pdflatex -interaction=nonstopmode paper.tex > paper.build.log
grep -E "^!|Overfull|undefined" paper.log || true
pdfinfo paper.pdf | grep -E "Pages|Date" || true
