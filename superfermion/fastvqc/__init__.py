"""FastVQC: exact structure-exploiting simulation for number-conserving XXZ circuits.

FastVQC compiles number-conserving exchange/ZZ circuits (for example brickwork
XXZ variational ansaetze) into sparse local-support schedules and evaluates
bipartition charge probabilities together with exact reverse-mode gradients.
The connected-defect solver computes rare transfer tails in cost governed by
local bridge activities rather than by the exponentially many raw bridge
histories.

The core modules (:mod:`circuit`, :mod:`support`, :mod:`connected`, and
:mod:`reference`) depend only on NumPy.  The matched sparse-window baseline in
:mod:`oracles` imports SciPy lazily when a flow certificate is compiled.

Typical use::

    import numpy as np
    from superfermion.fastvqc import XXZCircuit, ConnectedDefectPlan, brickwork

    circuit = brickwork(12, 4)
    plan = ConnectedDefectPlan(circuit, cells, max_deficit=2)
    angles = np.zeros((len(circuit.edges), 2))
    probabilities, gradient = plan.evaluate(angles, weights)
"""

from superfermion.fastvqc.circuit import (
    DEFICITS,
    OPTIONS,
    GateMap,
    PlanningBudget,
    PlanningLimit,
    Tape,
    XXZCircuit,
    absorb_same_side,
    brickwork,
    build_tape,
    candidate_history_count,
    chain_transport,
    charge_weights,
    decide_move,
    dense_minor_circuit,
    extended_precision_bits,
    gate_angles,
    kernels,
    loop_transport,
    occupations,
    permitted_options,
    transport_parameters,
    wire_filter,
)
from superfermion.fastvqc.connected import (
    ActivityBatch,
    ConnectedDefectPlan,
    LayerFactors,
    bridge_activity,
    bridge_regions,
    cell_edge_lists,
    charge_circuit_geometry,
    linked_groups,
    short_edge_cycles,
    ursell,
)
from superfermion.fastvqc.oracles import (
    ChargeFlow,
    JointSparseWindow,
    PreparedWindow,
    WindowFlow,
    prepare_window,
    suffix_changes,
    window_inputs,
)
from superfermion.fastvqc.reference import (
    dense_oracle,
    dense_record,
    high_precision_probability,
)
from superfermion.fastvqc.support import (
    BridgeTree,
    CellTape,
    History,
    LocalHistorySector,
    ProductTree,
    ReferenceZero,
    ReselectingSupport,
    SparseCellAdjoint,
    SupportAdjoint,
    commit_unscaled,
    defect_patterns,
    formal_exponential,
    polynomial_adjoint,
    polynomial_product,
    product_overlaps,
    product_partials,
    propagate,
    propagate_reverse,
)

__all__ = [
    # Circuit primitives
    "XXZCircuit",
    "brickwork",
    "absorb_same_side",
    "dense_minor_circuit",
    "loop_transport",
    "chain_transport",
    "transport_parameters",
    "candidate_history_count",
    "extended_precision_bits",
    # Gates, tapes, and planning
    "OPTIONS",
    "DEFICITS",
    "GateMap",
    "Tape",
    "PlanningBudget",
    "PlanningLimit",
    "gate_angles",
    "charge_weights",
    "kernels",
    "occupations",
    "decide_move",
    "build_tape",
    "wire_filter",
    "permitted_options",
    # Support solvers
    "SupportAdjoint",
    "ReselectingSupport",
    "SparseCellAdjoint",
    "ReferenceZero",
    "CellTape",
    "ProductTree",
    "BridgeTree",
    "History",
    "LocalHistorySector",
    "defect_patterns",
    "product_overlaps",
    "product_partials",
    "propagate",
    "propagate_reverse",
    "polynomial_product",
    "polynomial_adjoint",
    "formal_exponential",
    "commit_unscaled",
    # Connected-defect tail solver
    "ConnectedDefectPlan",
    "LayerFactors",
    "ActivityBatch",
    "charge_circuit_geometry",
    "cell_edge_lists",
    "short_edge_cycles",
    "bridge_regions",
    "bridge_activity",
    "ursell",
    "linked_groups",
    # Reference oracles
    "dense_oracle",
    "dense_record",
    "high_precision_probability",
    # Sparse-window baseline (lazy SciPy)
    "ChargeFlow",
    "WindowFlow",
    "PreparedWindow",
    "prepare_window",
    "window_inputs",
    "suffix_changes",
    "JointSparseWindow",
]
