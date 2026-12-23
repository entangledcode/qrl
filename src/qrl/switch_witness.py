"""
The quantum switch construct as a process, and a measurable causal witness for it.

The quantum switch is causally nonseparable, but it cannot violate a causal
inequality: its statistics in any device-independent game (such as the OCB
game) can be reproduced by a causally ordered process.  Its nonseparability is
therefore certified device-dependently, with a causal witness S:

    Tr[S W_sep] >= 0   for every causally separable process W_sep
    Tr[S W_switch] < 0

QRL's type Switch(d) describes the switch *construct*, with the control as an
input.  Following Araújo et al. (2015), the construct is a four-party process:

    P   past party, no input; prepares the control (output P_O, a qubit)
    A   first slot  (input A_I, output A_O)
    B   second slot (input B_I, output B_O)
    F   future party, no output; receives the control (input F, a qubit)

The target enters the first slot to act in state |0> and is discarded after
the second.  Subsystem order: P_O, A_I, A_O, B_I, B_O, F.

The witness shipped here is restricted to what a lab can run: P prepares one of
six control states, A and B each apply one of ten unitaries, F measures the
control in the |+>/|-> basis.  Its weights were computed by SDP and verified
(see `_switch_witness_data`):

    witness value on the switch construct            = -0.1694
    witness value on any causally separable process  >= 0
    optimal witness without lab restrictions         = -7/9 (worst-case noise)

The separable bound holds for every causally separable process, including
those where P's output classically chooses the order of A and B.
verify_exact_certificate() proves Tr[S W] >= -2^-17 (~ -7.6e-6) for all of
them in exact rational arithmetic, with no floating point in the check.

The certificate is device-dependent: it assumes A and B really apply the stated
unitaries, P really prepares the stated states and F really measures in the
stated basis.

References:
    Araújo, Branciard, Costa, Feix, Giarmatzi, Brukner (2015). Witnessing
    causal nonseparability. New Journal of Physics 17, 102001.
    arXiv:1506.03776, Sections II, IV and V.
    Chiribella, D'Ariano, Perinotti, Valiron (2013). Quantum computations
    without definite causal structure. Physical Review A 88, 022318.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from qrl.causal import ProcessMatrix
from qrl._switch_witness_data import PREDICTED_VALUE, TERMS

_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_I = np.eye(2, dtype=complex)
_R2 = np.sqrt(2.0)

#: The ten unitaries of Araújo et al. (2015), Eq. 85.
WITNESS_UNITARIES: Dict[str, np.ndarray] = {
    "I": _I, "X": _X, "Y": _Y, "Z": _Z,
    "(X+Y)/√2": (_X + _Y) / _R2, "(X-Y)/√2": (_X - _Y) / _R2,
    "(X+Z)/√2": (_X + _Z) / _R2, "(X-Z)/√2": (_X - _Z) / _R2,
    "(Y+Z)/√2": (_Y + _Z) / _R2, "(Y-Z)/√2": (_Y - _Z) / _R2,
}

#: Single-qubit states: P's control preparations and F's outcomes.
QUBIT_STATES: Dict[str, np.ndarray] = {
    "0": np.array([1, 0], dtype=complex),
    "1": np.array([0, 1], dtype=complex),
    "+": np.array([1, 1], dtype=complex) / _R2,
    "-": np.array([1, -1], dtype=complex) / _R2,
    "+i": np.array([1, 1j], dtype=complex) / _R2,
    "-i": np.array([1, -1j], dtype=complex) / _R2,
}

_DIM = 64  # P_O A_I A_O B_I B_O F, one qubit each


def _as_density(state: Union[np.ndarray, Sequence[complex]]) -> np.ndarray:
    s = np.asarray(state, dtype=complex)
    if s.ndim == 1:
        s = s / np.linalg.norm(s)
        return np.outer(s, s.conj())
    return s


def switch_process(
    d: int = 2,
    target: Optional[Union[np.ndarray, Sequence[complex]]] = None,
) -> ProcessMatrix:
    """
    Process matrix of the quantum switch construct, parties P, A, B, F.

    For target |psi>, W = sum_t |w_t><w_t| (t = the discarded target output) with

        |w_t> = |0>_{P_O} |0>_F  |psi>_{A_I} |1>>_{A_O B_I} |t>_{B_O}
              + |1>_{P_O} |1>_F  |psi>_{B_I} |1>>_{B_O A_I} |t>_{A_O}

    P's output decides the order and reaches F.  The process does not depend
    on the operations A and B perform, nor on the control state: P chooses the
    control when the construct is run.

    Args:
        d:      Target dimension (default 2).
        target: Target input state, vector or density matrix (default |0>).

    Returns:
        ProcessMatrix with parties ['P', 'A', 'B', 'F'],
        input_dims [1, d, d, 2], output_dims [2, d, d, 1].
    """
    rho_t = _as_density(np.eye(d)[0] if target is None else target)
    if rho_t.shape != (d, d):
        raise ValueError(f"target must be a {d}-dimensional state")

    D = 4 * d ** 4
    W = np.zeros((D, D), dtype=complex)
    evals, evecs = np.linalg.eigh(rho_t)
    for lam, psi in zip(evals, evecs.T):
        if lam < 1e-14:
            continue
        for t in range(d):
            w = np.zeros((2, d, d, d, d, 2), dtype=complex)   # P_O A_I A_O B_I B_O F
            for p in range(d):
                for i in range(d):
                    w[0, p, i, i, t, 0] += psi[p]   # A first: A_I = psi, A_O -> B_I
                    w[1, i, t, p, i, 1] += psi[p]   # B first: B_I = psi, B_O -> A_I
            v = w.reshape(-1)
            W += lam * np.outer(v, v.conj())
    return ProcessMatrix(
        W=W,
        parties=["P", "A", "B", "F"],
        input_dims=[1, d, d, 2],
        output_dims=[2, d, d, 1],
        description=f"Quantum switch construct (P, A, B, F; target d={d})",
    )


def _choi_unitary(U: np.ndarray) -> np.ndarray:
    """Choi operator of rho -> U rho U^dag on (input, output), transposed
    (Araújo et al. 2015 convention): |U*>><<U*| with |U>> = sum_i |i> (x) U|i>."""
    d = U.shape[0]
    v = sum(np.kron(np.eye(d)[i], U[:, i]) for i in range(d))
    return np.outer(v, v.conj()).conj()


def _choi_state(ket: np.ndarray) -> np.ndarray:
    """Choi operator of preparing |ket> (no input), transposed: conj(|ket><ket|)."""
    return np.outer(ket, ket.conj()).conj()


def _setting_operator(p: str, a: str, b: str, s: str) -> np.ndarray:
    ket = QUBIT_STATES[s]
    return np.kron(np.kron(np.kron(_choi_state(QUBIT_STATES[p]),
                                   _choi_unitary(WITNESS_UNITARIES[a])),
                           _choi_unitary(WITNESS_UNITARIES[b])),
                   np.outer(ket, ket.conj()))


@dataclass(frozen=True)
class SwitchWitness:
    """
    A causal witness for the qubit quantum switch construct that a lab can run.

    Each term is (P preparation, U_A, U_B, outcome, weight): P prepares the
    control, A applies U_A, B applies U_B, F measures the control and gets
    `outcome`.  From the outcome probabilities the witness value is

        value = sum(weight * p(outcome | P preparation, U_A, U_B))

    `value >= separable_bound` for every causally separable process; a value
    below it certifies causal nonseparability (device-dependently).

    Attributes:
        terms:            (P prep, U_A, U_B, F outcome, weight) tuples.
        predicted_value:  Value for the ideal switch construct (target |0>).
        separable_bound:  Lower bound over all causally separable processes.
        noise_tolerance:  Worst-case noise the witness tolerates on the switch.
    """

    terms: Tuple[Tuple[str, str, str, str, float], ...]
    predicted_value: float
    separable_bound: float = 0.0
    noise_tolerance: float = 0.0

    @property
    def settings(self) -> Tuple[Tuple[str, str, str], ...]:
        """The distinct (P preparation, U_A, U_B) configurations to run."""
        return tuple(sorted({(p, a, b) for p, a, b, _, _ in self.terms}))

    def operator(self) -> np.ndarray:
        """The witness operator S on P_O A_I A_O B_I B_O F."""
        S = np.zeros((_DIM, _DIM), dtype=complex)
        for p, a, b, s, c in self.terms:
            S += c * _setting_operator(p, a, b, s)
        return S

    def probabilities(self, process: Union[ProcessMatrix, np.ndarray]
                      ) -> Dict[Tuple[str, str, str, str], float]:
        """Outcome probabilities this process predicts for every term."""
        W = process.W if isinstance(process, ProcessMatrix) else np.asarray(process)
        if W.shape != (_DIM, _DIM):
            raise ValueError("expected a qubit switch process (P, A, B, F), shape (64, 64)")
        return {(p, a, b, s): float(np.trace(_setting_operator(p, a, b, s) @ W).real)
                for p, a, b, s, _ in self.terms}

    def evaluate(self, frequencies: Mapping[Tuple[str, str, str, str], float]) -> float:
        """Witness value from outcome frequencies, e.g. measured in a lab."""
        missing = [t[:4] for t in self.terms if t[:4] not in frequencies]
        if missing:
            raise KeyError(f"missing frequencies for {len(missing)} terms, e.g. {missing[0]}")
        return float(sum(c * frequencies[(p, a, b, s)] for p, a, b, s, c in self.terms))

    def value(self, process: Union[ProcessMatrix, np.ndarray]) -> float:
        """Witness value Tr[S W] of a process."""
        return self.evaluate(self.probabilities(process))

    def to_dict(self) -> Dict[str, object]:
        """Everything a lab needs to run the witness, as JSON-ready data.

        States are [re, im] amplitude lists and unitaries are matrices of
        [re, im] entries, in the computational basis.  The value is
        sum(weight * p(outcome | prep, U_A, U_B)) over `terms`.
        """
        cx = lambda z: [float(z.real), float(z.imag)]
        return {
            "witness": "quantum switch, qubit target prepared in |0>",
            "value": "sum of weight * p(outcome | prep, U_A, U_B) over terms",
            "separable_bound_exact": "-1/131072",
            "predicted_value": self.predicted_value,
            "states": {k: [cx(z) for z in v] for k, v in QUBIT_STATES.items()},
            "unitaries": {k: [[cx(z) for z in row] for row in U]
                          for k, U in WITNESS_UNITARIES.items()},
            "terms": [{"prep": p, "U_A": a, "U_B": b, "outcome": s, "weight": c}
                      for p, a, b, s, c in self.terms],
        }

    def export(self, path) -> None:
        """Write to_dict() to `path` as JSON (weights round-trip exactly)."""
        import json
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=1)

    def certifies(self, process: Union[ProcessMatrix, np.ndarray],
                  tol: float = 1e-9) -> bool:
        """True if the process's witness value is below the separable bound."""
        return self.value(process) < self.separable_bound - tol

    def __str__(self) -> str:
        return (f"SwitchWitness({len(self.settings)} settings, "
                f"predicted={self.predicted_value:+.4f}, "
                f"separable bound={self.separable_bound:g})")


# ------------------------------------------------------------------ #
# Exact certificate                                                    #
# ------------------------------------------------------------------ #
#
# Claim checked here, in exact rational arithmetic:
#
#     Tr[S W] >= 8 * TAU   for every causally separable process W
#
# where S is the shipped witness (its float weights taken as exact binary
# rationals).  Causally separable = classically controlled order (QC-CC):
# W = W_0 + W_1, W_k >= 0, W_0 obeying the comb conditions of P<A<B<F and W_1
# those of P<B<A<F, the P-level condition imposed on the sum only (Wechs,
# Abbott, Branciard 2026; Wei, Pang 2026).  Certificate: operators Q_0, Q_1, Y
# on the Pauli strings those conditions forbid, with
#
#     M_k = S - Q_k - Y - TAU * 1  positive definite  (k = 0, 1).
#
# Then Tr[S W] = sum_k Tr[(M_k + Q_k + Y + TAU) W_k] >= 8 * TAU, since
# Tr[Q_k W_k] = 0, Tr[Y (W_0 + W_1)] = 0 and Tr W = 8.

_PAULI = (
    np.eye(2, dtype=complex),
    np.array([[0, 1], [1, 0]], dtype=complex),
    np.array([[0, -1j], [1j, 0]], dtype=complex),
    np.array([[1, 0], [0, -1]], dtype=complex),
)


def _gaussian_integer_scaled(M: np.ndarray) -> Tuple[np.ndarray, int]:
    """Return (G, s2) with M = G / sqrt(s2), G a Gaussian-integer matrix, s2 in {1, 2}."""
    for s2 in (1, 2):
        G = M * np.sqrt(s2)
        if np.allclose(G, np.round(G.real) + 1j * np.round(G.imag), atol=1e-12):
            return np.round(G.real) + 1j * np.round(G.imag), s2
    raise ValueError("entries are not Gaussian integers over 1 or sqrt(2)")


def _exact_pauli_coeffs(op_int: np.ndarray, denom: int, n: int) -> Dict[Tuple[int, ...], "Fraction"]:
    """Pauli coefficients Tr[P op]/2^n of op = op_int / denom, op_int a
    Gaussian-integer Hermitian matrix on n qubits; exact Fractions."""
    from fractions import Fraction
    out = {}
    for idx in itertools.product(range(4), repeat=n):
        P = _PAULI[idx[0]]
        for j in idx[1:]:
            P = np.kron(P, _PAULI[j])
        t = np.trace(P @ op_int)
        assert abs(t.imag) < 1e-9 and abs(t.real - round(t.real)) < 1e-9
        v = int(round(t.real))
        if v:
            out[idx] = Fraction(v, denom * 2 ** n)
    return out


def _exact_witness_coeffs() -> Dict[Tuple[int, ...], "Fraction"]:
    """Exact Pauli coefficients of the shipped witness S on P_O A_I A_O B_I B_O F."""
    from fractions import Fraction

    def state_coeffs(ket, conj):
        v, s2 = _gaussian_integer_scaled(ket)
        rho = np.outer(v, v.conj())
        return _exact_pauli_coeffs(rho.conj() if conj else rho, s2, 1)

    def choi_coeffs(U):
        W, s2 = _gaussian_integer_scaled(U)
        v = sum(np.kron(np.eye(2)[i], W[:, i]) for i in range(2))
        return _exact_pauli_coeffs(np.outer(v, v.conj()).conj(), s2, 2)

    prep = {k: state_coeffs(QUBIT_STATES[k], True) for k in QUBIT_STATES}
    eff = {k: state_coeffs(QUBIT_STATES[k], False) for k in QUBIT_STATES}
    chois = {k: choi_coeffs(U) for k, U in WITNESS_UNITARIES.items()}

    # group terms by (P preparation, F outcome): S = sum prep (x) [sum_ab w A (x) B] (x) eff
    groups: Dict[Tuple[str, str], Dict[Tuple[int, ...], Fraction]] = {}
    for p, a, b, s, w in TERMS:
        g = groups.setdefault((p, s), {})
        wf = Fraction(w)
        for ia, ca in chois[a].items():
            for ib, cb in chois[b].items():
                key = ia + ib
                g[key] = g.get(key, 0) + wf * ca * cb
    S: Dict[Tuple[int, ...], Fraction] = {}
    for (p, s), mid in groups.items():
        for ip, cp in prep[p].items():
            for is_, cs in eff[s].items():
                for im, cm in mid.items():
                    key = ip + im + is_
                    S[key] = S.get(key, 0) + cp * cm * cs
    return {k: v for k, v in S.items() if v}


def _bareiss_positive_definite(A: List[List[int]]) -> bool:
    """Exact test that a symmetric integer matrix is positive definite:
    all leading principal minors > 0 (Sylvester), by fraction-free elimination."""
    M = [row[:] for row in A]
    n = len(M)
    prev = 1
    for k in range(n):
        if M[k][k] <= 0:            # M[k][k] is the (k+1)-th leading principal minor
            return False
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * M[k][k] - M[i][k] * M[k][j]) // prev
        prev = M[k][k]
    return True


def _forbidden_by_order(k: Tuple[int, ...], first_out: int, second_in: int,
                        second_out: int) -> bool:
    """True if every W_k obeying the comb conditions of its order has zero
    coefficient on the Pauli string k (positions P_O A_I A_O B_I B_O F):
    Tr_F W = W' (x) 1 on the second output, and Tr_{second input} W' = W'' (x) 1
    on the first output."""
    if k[5] != 0:
        return False
    if k[second_out] != 0:
        return True
    return k[second_in] == 0 and k[first_out] != 0


def _supports_ok(Q0: Dict, Q1: Dict, Y: Dict) -> bool:
    """The support conditions the certificate relies on: Tr[Q_k W_k] = 0 for
    each order, and Tr[Y (W_0 + W_1)] = 0 (normalisation at P's output)."""
    return (all(_forbidden_by_order(k, 2, 3, 4) for k in Q0)          # P < A < B < F
            and all(_forbidden_by_order(k, 4, 1, 2) for k in Q1)      # P < B < A < F
            and all(k[0] != 0 and not any(k[1:]) for k in Y))


def verify_exact_certificate() -> Dict[str, object]:
    """
    Check, in exact rational arithmetic, that the shipped witness satisfies

        Tr[S W] >= 8 * TAU   for every causally separable process W,

    with the certificate in qrl._switch_witness_cert (TAU ~ -1e-6).  No
    floating point enters the check: S is rebuilt from the shipped weights as
    exact rationals, and positivity of M_0, M_1 is decided by integer
    elimination.  The supports of Q_0, Q_1 and Y are checked too: without
    that, positivity alone would prove nothing.  Takes a few seconds.

    Returns:
        dict with 'valid' (bool), 'separable_bound' (Fraction, = 8 TAU),
        'branches' (positive-definiteness of M_0 and M_1) and 'supports' (bool).
    """
    from fractions import Fraction
    from qrl._switch_witness_cert import TAU_NUM, TAU_DEN, Q0, Q1, Y

    S = _exact_witness_coeffs()
    if any(sum(1 for j in k if j == 2) % 2 for k in S):
        raise ValueError("witness has imaginary Pauli components; the certificate assumes S real")
    tau = Fraction(TAU_NUM, TAU_DEN)
    as_dict = lambda rows: {tuple(int(c) for c in k): Fraction(n, d) for k, n, d in rows}
    Yd, Q0d, Q1d = as_dict(Y), as_dict(Q0), as_dict(Q1)
    supports = _supports_ok(Q0d, Q1d, Yd)
    results = []
    for Q in (Q0d, Q1d):
        coeffs = dict(S)
        for k, v in list(Q.items()) + list(Yd.items()):
            coeffs[k] = coeffs.get(k, 0) - v
        coeffs[(0,) * 6] = coeffs.get((0,) * 6, 0) - tau
        den = 1
        for v in coeffs.values():
            if v:
                den = math.lcm(den, v.denominator)
        M = [[0] * 64 for _ in range(64)]
        for k, v in coeffs.items():
            if not v:
                continue
            P = _PAULI[k[0]]
            for j in k[1:]:
                P = np.kron(P, _PAULI[j])
            P = np.round(P.real).astype(int)          # real Pauli strings: entries 0, +-1
            vi = int(v * den)
            rows, cols = np.nonzero(P)
            for r, c in zip(rows, cols):
                M[r][c] += vi * int(P[r, c])
        results.append(_bareiss_positive_definite(M))
    return {"valid": all(results) and supports, "separable_bound": 8 * tau,
            "branches": results, "supports": supports}


@lru_cache(maxsize=1)
def switch_witness() -> SwitchWitness:
    """The precomputed lab witness for the qubit quantum switch construct."""
    return SwitchWitness(
        terms=tuple(TERMS),
        predicted_value=PREDICTED_VALUE,
        separable_bound=0.0,
        noise_tolerance=-PREDICTED_VALUE,
    )
