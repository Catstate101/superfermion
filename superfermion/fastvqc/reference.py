"""Independent reference oracles for validating FastVQC results.

These routines are intentionally simple and exponential in circuit width.
They provide exact small-instance ground truth for probabilities, Kraus
record branches, and arbitrary-precision rare-event checks.
"""

from __future__ import annotations

import numpy as np

from superfermion.fastvqc.circuit import _coerce_integer, gate_angles

__all__ = ["dense_oracle", "dense_record", "high_precision_probability"]


def dense_oracle(circuit, angles):
    """Simulate the full statevector and histogram final right-region charges.

    Args:
        circuit: :class:`~superfermion.fastvqc.circuit.XXZCircuit`.
        angles: ``(len(circuit.edges), 2)`` exchange and phase angles.

    Returns:
        Real probability vector of length ``total_particles + 1`` where entry
        ``q`` is the probability that the right region contains ``q``
        particles.  Charges outside ``0..total_particles`` are impossible and
        are not represented in the returned array.
    """
    angles = gate_angles(angles, len(circuit.edges))
    psi = np.zeros(1 << circuit.width, dtype=complex)
    psi[circuit.initial] = 1
    for (a, b), (theta, phase) in zip(circuit.edges, angles, strict=True):
        even, odd = np.exp(-0.5j * phase), np.exp(0.5j * phase)
        gate = np.array(
            [
                [even, 0, 0, 0],
                [0, odd * np.cos(theta), -1j * odd * np.sin(theta), 0],
                [0, -1j * odd * np.sin(theta), odd * np.cos(theta), 0],
                [0, 0, 0, even],
            ]
        )
        shape = (2,) * circuit.width
        view = np.moveaxis(psi.reshape(shape, order="F"), (a, b), (0, 1))
        value = (gate @ view.reshape(4, -1)).reshape(view.shape)
        psi = np.moveaxis(value, (0, 1), (a, b)).ravel(order="F")
    labels = [(word >> circuit.cut).bit_count() for word in range(len(psi))]
    return np.bincount(
        labels,
        weights=np.abs(psi) ** 2,
        minlength=circuit.initial.bit_count() + 1,
    )


def dense_record(circuit, angles):
    """Simulate Kraus branches that record the net transfer across the cut.

    Args:
        circuit: :class:`~superfermion.fastvqc.circuit.XXZCircuit`.
        angles: ``(len(circuit.edges), 2)`` exchange and phase angles.

    Returns:
        Real probability vector indexed by final right-region charge ``0``
        through ``total_particles``.  This is the dephased (measurement
        record) distribution: coherent interference between branches that
        transferred different numbers of particles across bridge gates is
        removed.
    """
    angles = gate_angles(angles, len(circuit.edges))
    initial = np.zeros(1 << circuit.width, dtype=complex)
    initial[circuit.initial] = 1.0
    branches = [initial]
    bridge_ids = set(circuit.bridges)
    right_bits = np.arange(4) % 2
    transfer = right_bits[:, None] - right_bits
    shape = (2,) * circuit.width
    for i, ((a, b), (theta, phase)) in enumerate(
        zip(circuit.edges, angles, strict=True)
    ):
        even, odd = np.exp(-0.5j * phase), np.exp(0.5j * phase)
        stay, change = odd * np.cos(theta), -1j * odd * np.sin(theta)
        gate = np.array(
            [
                [even, 0, 0, 0],
                [0, stay, change, 0],
                [0, change, stay, 0],
                [0, 0, 0, even],
            ]
        )
        matrices = (
            [gate * (transfer == k) for k in (-1, 0, 1)] if i in bridge_ids else [gate]
        )
        after = []
        for psi in branches:
            view = np.moveaxis(psi.reshape(shape, order="F"), (a, b), (0, 1))
            for matrix in matrices:
                applied = (matrix @ view.reshape(4, -1)).reshape(view.shape)
                if np.any(applied):
                    after.append(np.moveaxis(applied, (0, 1), (a, b)).ravel(order="F"))
        branches = after
    masses = np.sum(np.abs(branches) ** 2, axis=0)
    labels = [(word >> circuit.cut).bit_count() for word in range(len(initial))]
    return np.bincount(labels, weights=masses, minlength=circuit.initial.bit_count() + 1)


def high_precision_probability(circuit, angles, charge, mp):
    """Compute one charge probability in arbitrary precision with ``mpmath``.

    Args:
        circuit: :class:`~superfermion.fastvqc.circuit.XXZCircuit`.
        angles: Two-column sequence of exchange and phase angles.  Entries may
            be Python numbers, strings, or ``mp.mpf`` values.
        charge: Requested right-region particle number.
        mp: The imported ``mpmath`` module (or a compatible namespace exposing
            ``mpc``, ``expj``, ``cos``, ``sin``, ``fsum``, and ``mpf`` when
            string angle entries are supplied).

    Returns:
        Arbitrary-precision probability for the requested charge sector.
    """
    charge = _coerce_integer(charge, "charge")
    state = {circuit.initial: mp.mpc(1)}
    for (a, b), (theta, phase) in zip(circuit.edges, angles, strict=True):
        if isinstance(theta, str):
            theta = mp.mpf(theta)
        if isinstance(phase, str):
            phase = mp.mpf(phase)
        pa, pb = 1 << a, 1 << b
        plus, minus = mp.expj(phase / 2), mp.expj(-phase / 2)
        after = {}
        for word, amplitude in state.items():
            if bool(word & pa) == bool(word & pb):
                after[word] = after.get(word, 0) + minus * amplitude
            else:
                other = word ^ pa ^ pb
                after[word] = after.get(word, 0) + plus * mp.cos(theta) * amplitude
                after[other] = after.get(other, 0) - 1j * plus * mp.sin(theta) * amplitude
        state = after
    return mp.fsum(
        abs(v) ** 2
        for word, v in state.items()
        if (word >> circuit.cut).bit_count() == charge
    )
