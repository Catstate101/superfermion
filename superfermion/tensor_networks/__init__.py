"""Native tensor-network ansatze and Superfermion interoperability.

Provides pure NumPy/opt_einsum implementations of Matrix Product States (MPS),
Matrix Product Operators (MPO), Tree Tensor Networks (TTN), 2D and 3D
Projected Entangled Pair States (PEPS / PEPS3D), a binary MERA, and a generic
tensor-network contraction graph, together with bridge utilities connecting
them to every
Superfermion backend (statevector, mps, stabilizer, density_matrix, and the
``sf.cat`` planner) on both the Python and Rust paths.

This subpackage is additive: importing it never modifies existing
Superfunction modules or the Rust extension.
"""

from ._common import (
    PAULI_CODES,
    PAULI_LETTERS,
    apply_observable_dense,
    apply_pauli_term_dense,
    apply_two_qubit_axes,
    bits_from_counts_key,
    counts_key_from_bits,
    expectation_dense_terms,
    is_unitary,
    isometry_residual,
    iter_circuit_gates,
    parse_observable,
    pauli_matrix,
    real_if_close,
    sample_counts_from_probabilities,
    svd_truncate,
    terms_to_labels,
    vec_to_tensor,
    tensor_to_vec,
)
from .core import TensorNetwork
from .mera import MERA
from .mps import MPO, MPS
from .peps import PEPS
from .peps3d import PEPS3D
from .ttn import TTN
from .interop import (
    PurePythonState,
    evolve_circuit,
    from_rust_mps,
    from_sf_cat,
    from_sf_state,
    simulate_tn,
    to_sf_state,
)

__all__ = [
    # Core graph contraction
    "TensorNetwork",
    # Ansatze
    "MPS",
    "MPO",
    "TTN",
    "PEPS",
    "PEPS3D",
    "MERA",
    # Interoperability / integration
    "PurePythonState",
    "from_rust_mps",
    "from_sf_state",
    "from_sf_cat",
    "to_sf_state",
    "evolve_circuit",
    "simulate_tn",
    # Common helpers
    "PAULI_LETTERS",
    "PAULI_CODES",
    "pauli_matrix",
    "vec_to_tensor",
    "tensor_to_vec",
    "counts_key_from_bits",
    "bits_from_counts_key",
    "svd_truncate",
    "is_unitary",
    "isometry_residual",
    "parse_observable",
    "terms_to_labels",
    "apply_pauli_term_dense",
    "expectation_dense_terms",
    "apply_observable_dense",
    "apply_two_qubit_axes",
    "real_if_close",
    "sample_counts_from_probabilities",
    "iter_circuit_gates",
]
