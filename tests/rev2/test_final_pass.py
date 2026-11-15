"""Final pass: deterministic person folds; one B2 source for every printed B2 number;
the vectorised dcee-equivalent reproduces the stored dcee estimate."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from pgrad.baselines import person_folds

ROOT = Path(__file__).resolve().parents[2]


def test_person_folds_deterministic_balanced_order_free():
    ids = [f"u{i}" for i in range(37)]
    f1 = person_folds(ids, 5, 20261115)
    f2 = person_folds(ids[::-1], 5, 20261115)[::-1]
    assert (f1 == f2).all()
    assert np.bincount(f1).max() - np.bincount(f1).min() <= 1
    assert not (person_folds(ids, 5, 20261116) == f1).all()


def test_printed_b2_numbers_have_one_source():
    fixed = json.loads((ROOT / "results/rev2/b2_fixed.json").read_text())["results"]
    q = fixed["drinkless_primary_outcome"]
    macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", (ROOT / "paper/numbers_rev.tex").read_text()))
    assert macros["BtwoV"] == f"{q['gamma']['29']['estimate']:.2f}" == macros["ExpBBtwoV"]
    assert macros["BtwoCseven"] == f"{q['C7']['estimate']:.2f}" == macros["ExpBBtwoCseven"]
    row = [line for line in (ROOT / "paper/tables/rev/expB.tex").read_text().splitlines() if line.startswith("Score, B2 &")][0]
    assert f"{q['gamma']['29']['estimate']:.2f} ({q['gamma']['29']['se']:.2f})" in row
    body = (ROOT / "paper/paper.tex").read_text()
    assert "DLsensBtwo" not in body


@pytest.mark.skipif(not (ROOT / "results/rev/expF_data/decisions.csv").exists(), reason="person-level data not present")
def test_dcee_equivalent_reproduces_stored_dcee():
    import sys
    sys.path.insert(0, str(ROOT / "experiments" / "rev2"))
    from b2_dcee_coverage import dcee_from_weights, dcee_parts, setup
    D = setup(dict(n_folds=5, fold_seed=20261115))
    A = D["df"].A.to_numpy().astype(float)
    est = dcee_from_weights(dcee_parts(D, A), np.ones((1, D["n"])))[0]
    r = json.loads((ROOT / "results/rev/expF_data/dcee_out.json").read_text())
    assert abs(est - r["fit"]["estimate"]) < 1e-4
