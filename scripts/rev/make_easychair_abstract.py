"""submission/easychair_abstract.txt: the paper's abstract as plain Unicode text, macros expanded
from paper/numbers*.tex (so it matches the PDF)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "paper"
defs = {}
for f in ("numbers.tex", "numbers_rev.tex", "numbers_cr.tex"):
    defs.update(dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", (P / f).read_text())))
tex = (P / "paper.tex").read_text()
a = tex[tex.index(r"\begin{abstract}") + len(r"\begin{abstract}"):tex.index(r"\end{abstract}")].strip()
a = re.sub(r"\\([A-Za-z]+)\{\}", lambda m: defs.get(m.group(1), m.group(0)), a)
a = re.sub(r"\\([A-Za-z]+)(?![A-Za-z])", lambda m: defs.get(m.group(1), m.group(0)), a)
SUBS = [(r"\emph{often}", "often"), (r"\emph{horizon curve}", "horizon curve"), (r"\hat\Gamma", "Γ̂"),
        (r"\hat C_7", "Ĉ₇"), (r"\Gamma", "Γ"), (r"$\times$", "×"), (r"\%", "%"), (r"i.i.d.\ ", "i.i.d. "),
        ("--", "–"), ("$", ""), ("~", " ")]
a = re.sub(r"\\emph\{([^}]*)\}", r"\1", a)
for x, y in SUBS:
    a = a.replace(x, y)
a = re.sub(r"(?<![\w.])-(\d)", "−\\1", a)
a = re.sub(r"\[([^\],]*),([^\]]*)\]", r"[\1, \2]", a)
a = re.sub(r"(?<=\S)=(?=\S)", " = ", a)
a = re.sub(r"\s+", " ", a).strip()
assert "\\" not in a and "{" not in a, a
(ROOT / "submission" / "easychair_abstract.txt").write_text(a + "\n")
title = re.search(r"\\title\{(.*?)\}", tex, re.S).group(1).replace("\\\\", " ")
(ROOT / "submission" / "easychair_title.txt").write_text(re.sub(r"\s+", " ", title).strip() + "\n")
print(title.replace("\\\\", " "), "\n", a, "\n", len(a.split()), "words")
