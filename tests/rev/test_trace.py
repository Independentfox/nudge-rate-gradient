"""Every number in the revised paper traces to generated files (REV-060). The submitted version
was traced in REV-000 (results/rev/number_trace.csv, committed with tag v1-submitted unchanged)."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.slow
@pytest.mark.skipif(shutil.which("pdftotext") is None or not (ROOT / "paper" / "paper.pdf").exists(),
                    reason="needs pdftotext and a compiled paper")
def test_revised_pdf_numbers_trace():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "rev" / "trace_revised.py")],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
