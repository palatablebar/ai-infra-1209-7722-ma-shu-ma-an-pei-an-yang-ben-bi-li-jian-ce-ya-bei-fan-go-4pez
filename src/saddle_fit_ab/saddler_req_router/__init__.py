"""Horse-rider saddler request normalization and HMAC-SHA256 orthogonal layer splitting."""

from .contracts import DisciplineKind, FittingOrder, OrthoAssignment, OrthoLayerConfig
from .service import assign_orthogonal_layers, hmac_bucket_slot, parse_fitting_order

__all__ = [
    "DisciplineKind",
    "FittingOrder",
    "OrthoAssignment",
    "OrthoLayerConfig",
    "assign_orthogonal_layers",
    "hmac_bucket_slot",
    "parse_fitting_order",
]
