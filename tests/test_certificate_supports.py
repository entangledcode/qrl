"""The exact certificate's support conditions, and the reduction to qubit targets
(target dimension d to dimension 2)."""

import numpy as np
import pytest

import qrl._switch_witness_cert as cert
from qrl.switch_witness import switch_process, verify_exact_certificate


def test_shipped_certificate_has_the_right_supports():
    r = verify_exact_certificate()
    assert r["supports"] and r["valid"]


@pytest.mark.parametrize("name,key", [
    ("Q0", (0, 0, 0, 0, 0, 1)),      # F not traced out: allowed in W_0
    ("Q0", (0, 0, 1, 1, 0, 0)),      # A -> B signalling: allowed when A is first
    ("Q1", (0, 1, 0, 0, 1, 0)),      # B -> A signalling: allowed when B is first
    ("Y", (1, 1, 0, 0, 0, 0)),       # not a condition on P's output alone
])
def test_a_coefficient_on_an_allowed_string_is_rejected(monkeypatch, name, key):
    tiny = (key, 1, 2 ** 60)         # too small to affect positive definiteness
    monkeypatch.setattr(cert, name, list(getattr(cert, name)) + [tiny])
    r = verify_exact_certificate()
    assert all(r["branches"])        # positivity alone does not notice
    assert not r["supports"] and not r["valid"]


@pytest.mark.parametrize("d", [2, 3, 4])
def test_reduction_maps_the_qudit_switch_to_the_qubit_switch(d):
    J = np.eye(d)[:, :2]
    kappa = [J.T] + [np.outer([1, 0], np.eye(d)[k]) for k in range(2, d)]
    W, out = switch_process(d).W, 0
    for a in kappa:
        for b in kappa:
            V = np.eye(2)
            for m in (a, J.T, b, J.T, np.eye(2)):
                V = np.kron(V, m)
            out = out + V @ W @ V.T
    assert np.allclose(out, switch_process(2).W, atol=1e-12)
