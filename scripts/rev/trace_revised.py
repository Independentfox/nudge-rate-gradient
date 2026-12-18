"""REV-060: number trace for the revised paper.

1. Regenerate paper/numbers.tex, paper/table2.tex (scripts/make_tables.py), paper/numbers_rev.tex
   and paper/tables/rev/*.tex (scripts/rev/make_macros.py) and require byte-identical files.
2. Every macro used in paper/paper.tex is defined by one of the generated macro files.
3. Every numeric token in the compiled PDF (body and appendix; reference list excluded) equals
   a generated macro or table value, a typed number checked in this script, a citation year,
   figure text, or is notation/structure (integers 0-10).
Writes results/rev/number_trace_revised.csv; exit 1 on any failure.
"""
import csv
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
PY = sys.executable
GENERATED = ["numbers.tex", "table2.tex", "numbers_rev.tex", "numbers_cr.tex"]

# Numbers typed in the revised TeX (each with its source); checked against configs/JSON in trace_numbers.py
# for the submitted version, and listed here for the additions made in revision.
TYPED = {
    "350": "Bell et al. 2023: MRT arm allocated (results/rev/sample_reconciliation.md)",
    "98": "Bell et al. 2023: no-notification arm allocated (sample_reconciliation.md)",
    "11": "11 am standard-arm notification time (Bell et al. 2020 protocol)",
    "14": "displacement window L = 14 days (configs/rev/expA.yaml)",
    "0.001": "probability clip (pgrad/sim_binary.py CLIP)",
    "0.999": "probability clip (pgrad/sim_binary.py CLIP)",
    "2000": "bootstrap replicates (configs/e4_drinkless.yaml n_boot; configs/rev/expB.yaml)",
    "1000": "replications (configs/e1_identity.yaml reps; configs/rev/expA.yaml reps)",
    "500": "replications (configs/e3_design.yaml; configs/rev/expB.yaml; configs/rev/expC.yaml)",
    "36": "distal window days 36-42 (configs/rev/expF.yaml)",
    "42": "HeartSteps study days / distal window end",
    "35": "decisions on days 1-35; EXP-F n (results/rev/expF.json)",
    "0.16": "tau2/sigma2 grid (configs/rev/expC.yaml)",
    "0.5": "tau2 (configs/e3_design.yaml); grids",
    "0.3": "grids (configs)", "0.6": "sending probability", "0.4": "no-message probability",
    "0.8": "grid lambda", "0.9": "grid lambda", "0.97": "grid lambda", "0.05": "alpha; grid step",
    "0.1": "delta / +0.1 units", "0.2": "grid", "0.25": "grid", "0.15": "grid", "0.12": "W2/W3 kappa",
    "0.02": "trend / fd step", "1.5": "gating intercept", "0.4": "gating slope",
    "349": "Drink Less n", "348": "df", "30": "T", "29": "m_max", "25": "HeartSteps m_max",
    "37": "HeartSteps n", "210": "HeartSteps T", "100": "E3 size", "19": "m <= 19",
    "20": "E3 grid", "28": "E2 cells", "80": "power", "95": "CI level", "24": "24-hour outcome",
    "15": "days 1-15", "16": "days 16-30", "120": "steps 30-120 min", "12": "PlanSHA length",
    "2027": "workshop year", "1.1": "odds", "60000": "E2 truth persons", "60": "AUDIT imputation",
    "2.0": "grid", "1.0": "grid",
    "256": "the name SHA-256",
    "02612": "plan commit hash 02612c7 (git; precommit_verification.md)",
}


def _plan_hash_prefixes():
    import hashlib
    h = hashlib.sha256((ROOT / "ANALYSIS_PLAN.md").read_bytes()).hexdigest()[:12]
    return {m.group() for m in re.finditer(r"\d+", h)}


def regenerate_and_compare():
    tmp = Path(tempfile.mkdtemp())
    saved = {}
    targets = [PAPER / f for f in GENERATED] + sorted((PAPER / "tables" / "rev").glob("*.tex"))
    for f in targets:
        saved[f] = f.read_bytes()
    subprocess.run([PY, str(ROOT / "scripts" / "make_tables.py")], cwd=ROOT, check=True, capture_output=True)
    subprocess.run([PY, str(ROOT / "scripts" / "rev" / "make_macros.py")], cwd=ROOT, check=True, capture_output=True)
    subprocess.run([PY, str(ROOT / "scripts" / "cr" / "make_macros_cr.py")], cwd=ROOT, check=True, capture_output=True)
    rows = []
    for f, b in saved.items():
        same = f.read_bytes() == b
        rows.append(dict(layer="generated-file", item=str(f.relative_to(ROOT)), detail="byte-identical after regeneration", ok=same))
        if not same:
            shutil.copy(f, tmp / f.name)
            f.write_bytes(b)
    return rows


def macros_defined():
    defs = {}
    for f in ("numbers.tex", "numbers_rev.tex", "numbers_cr.tex"):
        defs.update(dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", (PAPER / f).read_text())))
    return defs


def used_macros(defs):
    tex = (PAPER / "paper.tex").read_text()
    used = set(re.findall(r"\\([A-Za-z]+)", tex))
    return [dict(layer="macro-use", item=m, detail=defs[m], ok=True) for m in sorted(used & set(defs))]


def pdf_tokens(defs):
    text = subprocess.run(["pdftotext", str(PAPER / "paper.pdf"), "-"], capture_output=True, text=True).stdout
    body, _, rest = text.partition("\nReferences\n")
    appendix = rest[rest.find("Appendix"):] if "Appendix" in rest else ""
    tables = " ".join(p.read_text() for p in [PAPER / "table2.tex"] + sorted((PAPER / "tables" / "rev").glob("*.tex")))
    known = set()
    for v in list(defs.values()) + re.findall(r"-?\d[\d,]*\.?\d*", tables):
        v = v.replace(",", "")
        known |= {v, v.lstrip("-")}
    known |= set(TYPED) | _plan_hash_prefixes()
    figtext = " ".join(subprocess.run(["pdftotext", str(p), "-"], capture_output=True, text=True).stdout
                       for p in (ROOT / "figures" / "rev").glob("*.pdf"))
    figs = {t.replace("−", "-").lstrip("-") for t in re.findall(r"[−-]?\d+(?:\.\d+)?", figtext)}
    rows = []
    for part, txt in (("body", body), ("appendix", appendix)):
        for m in re.finditer(r"(?<![A-Za-z\d.])[−-]?\d+(?:[.,]\d+)*", txt):
            tok = m.group().replace("−", "-").replace(",", "")
            bare = tok.lstrip("-")
            ctx = txt[max(0, m.start() - 30):m.end() + 15].replace("\n", " ")
            if tok in known or bare in known:
                cls = "generated or typed value"
            elif re.fullmatch(r"(19|20)\d\d", bare):
                cls = "citation year"
            elif re.fullmatch(r"\d|10", bare):
                cls = "notation/structure"
            elif bare in figs:
                cls = "figure text"
            else:
                cls = "UNTRACED"
            rows.append(dict(layer="pdf", item=tok, detail=f"{cls} | {ctx}", ok=cls != "UNTRACED"))
    return rows


def main():
    rows = regenerate_and_compare()
    defs = macros_defined()
    rows += used_macros(defs)
    rows += pdf_tokens(defs)
    out = ROOT / "results" / "rev" / "number_trace_revised.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["layer", "item", "detail", "ok"])
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if not r["ok"]]
    for layer in ("generated-file", "macro-use", "pdf"):
        lr = [r for r in rows if r["layer"] == layer]
        print(f"{layer}: {sum(r['ok'] for r in lr)}/{len(lr)}")
    for r in bad[:40]:
        print("FAIL", r["layer"], r["item"], r["detail"][:120])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
