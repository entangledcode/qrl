"""The payoff example: a wrong causal claim is a type error that carries its proof.

A process-matrix validity check accepts the switch and its dephased (classically
controlled) copy alike; the witness and the type checker tell them apart.
"""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from qrl.causal import ProcessMatrix
from qrl.lang import check, parse
from qrl.lang.errors import QRLTypeError
from qrl.switch_witness import switch_process, switch_witness, verify_exact_certificate

EXAMPLE = Path(__file__).parents[1] / "examples" / "lang" / "wrong_order.qrl"


def _claim(cls, d=2):
    if d == 2:
        x, z = "[[0, 1], [1, 0]]", "[[1, 0], [0, -1]]"
    else:
        x = z = "[[1, 0, 0], [0, 1, 0], [0, 0, 1]]"
    return f"let S : {cls}({d}) = switch(cptp({x}), cptp({z}), |+>) in S"


def dephased_switch():
    """The switch with the control's coherence removed at F: classical control."""
    sw = switch_process(2)
    Z = np.kron(np.eye(32), np.diag([1, -1]))
    return ProcessMatrix(W=(sw.W + Z @ sw.W @ Z) / 2, parties=sw.parties,
                         input_dims=sw.input_dims, output_dims=sw.output_dims)


def p_minus(pm):
    return switch_witness().probabilities(pm)[("+", "X", "Z", "-")]


def test_example_is_rejected_with_the_witness():
    with pytest.raises(QRLTypeError) as e:
        check(parse(EXAMPLE.read_text()))
    assert "-0.1694" in str(e.value) and "600 settings" in str(e.value)


@pytest.mark.parametrize("cls,d", [("QCFO", 2), ("QCCC", 2), ("QCCC", 3)])
def test_separable_claims_carry_the_witness(cls, d):
    with pytest.raises(QRLTypeError, match="certified causally nonseparable"):
        check(parse(_claim(cls, d)))


def test_other_claims():
    with pytest.raises(QRLTypeError, match="inside QC-QC"):
        check(parse(_claim("Noncausal")))
    with pytest.raises(QRLTypeError) as e:          # dimension mismatch: no causal reason
        check(parse(_claim("QCCC").replace("QCCC(2)", "QCCC(3)")))
    assert "certified" not in str(e.value)
    assert str(check(parse(_claim("QCQC")))) == "QCQC(2)"


def test_validity_alone_does_not_separate_them():
    sw, cc = switch_process(2), dephased_switch()
    assert sw.is_valid() and cc.is_valid()
    w = switch_witness()
    assert w.certifies(sw) and not w.certifies(cc)
    assert np.isclose(p_minus(sw), 1) and np.isclose(p_minus(cc), 0.5)


def test_export_round_trips(tmp_path):
    w = switch_witness()
    w.export(tmp_path / "w.json")
    data = json.loads((tmp_path / "w.json").read_text(encoding="utf-8"))
    assert [(t["prep"], t["U_A"], t["U_B"], t["outcome"], t["weight"])
            for t in data["terms"]] == [tuple(t) for t in w.terms]
    assert Fraction(data["separable_bound_exact"]) == verify_exact_certificate()["separable_bound"]
    for name, U in data["unitaries"].items():
        U = np.array(U) @ [1, 1j]
        assert np.allclose(U @ U.conj().T, np.eye(2))
