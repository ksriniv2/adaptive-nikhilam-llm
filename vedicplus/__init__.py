"""
vedicplus: Vedic Mathematics Engine for Modern Linear Algebra & Hardware Acceleration.

Formalized from Swami Bharati Krishna Tirtha (1965) and Brahmagupta (628 CE)
for dense matrix multiplication, parallel MAC architectures, and fast matrix operations.
"""

from vedicplus.matrix.urdhva_tiryagbhyam import (
    urdhva_tiryagbhyam_matmul,
    urdhva_outer_product_matmul,
    urdhva_tiled_matmul,
    urdhva_bit_multiplier,
    urdhva_vedicmaths_matmul,
    urdhva_matrix_cell_trace,
    verify_matrix_product_casting_nines,
)
from vedicplus.matrix.sankalana_vyavakalan import (
    sankalana_vyavakalan_matmul,
    OperationStats,
)
from vedicplus.matrix.bhavana import (
    bhavana_2x2_matmul,
    bhavana_circulant_matmul,
    is_circulant,
)
from vedicplus.matrix.lopana_sthapana import (
    lopana_sthapana_lu,
    lopana_sthapana_solve,
    paravartya_matrix_inverse,
)
from vedicplus.matrix.hardware_pe import (
    VedicProcessingElement,
    SystolicArraySimulator,
)
from vedicplus.matrix.nikhilam import (
    nikhilam_scalar_multiply,
    nikhilam_quantized_matmul,
    nikhilam_matrix_cell_trace,
    generate_realistic_llm_quantized_weights,
    NikhilamExecutionProfile,
)

__version__ = "1.0.0"
__all__ = [
    "urdhva_tiryagbhyam_matmul",
    "urdhva_outer_product_matmul",
    "urdhva_tiled_matmul",
    "urdhva_bit_multiplier",
    "urdhva_vedicmaths_matmul",
    "urdhva_matrix_cell_trace",
    "verify_matrix_product_casting_nines",
    "sankalana_vyavakalan_matmul",
    "OperationStats",
    "bhavana_2x2_matmul",
    "bhavana_circulant_matmul",
    "is_circulant",
    "lopana_sthapana_lu",
    "lopana_sthapana_solve",
    "paravartya_matrix_inverse",
    "VedicProcessingElement",
    "SystolicArraySimulator",
    "nikhilam_scalar_multiply",
    "nikhilam_quantized_matmul",
    "nikhilam_matrix_cell_trace",
    "generate_realistic_llm_quantized_weights",
    "NikhilamExecutionProfile",
]
