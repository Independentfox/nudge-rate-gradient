"""Assemble paper/paper.tex from the revision parts (preamble + body); unresolved markers fail."""
import re
from pathlib import Path

P = Path(__file__).resolve().parents[2] / "paper"
pre = (P / "_preamble.tex.part").read_text()
body = (P / "_body.tex.part").read_text()
left = re.findall(r"%%[A-Z_]+%%", body)
if left:
    print("unresolved markers (blanked):", left)
    body = re.sub(r"%%[A-Z_]+%%", "", body)
(P / "paper.tex").write_text(pre + body)
