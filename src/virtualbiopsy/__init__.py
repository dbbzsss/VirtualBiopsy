"""VirtualBiopsy: histology- and geometry-guided multi-core spatial sampling."""

from .engine import (
    ARMS,
    SUPPORTED,
    frozen_plan,
    operation_plan,
    plan_sampling,
    read_mask,
    summarize,
    validated,
)
from .assessment import loss49, oracle49
from .histology import (
    DEFAULT_PHIKON2_MODEL_ID,
    DEFAULT_PHIKON2_REVISION,
    build_color_repr,
    build_morph_repr,
    combine_geom_morph_scores,
    compute_discordance_stats,
    compute_equivalent_radius_mm,
    compute_grts_scores,
    compute_kernel_mmd_sq,
    compute_kmeans_scores,
    extract_phikon2_spot_embeddings,
    ij_to_xy_mm,
    pick_min_tiebreak,
    robust_z_pool,
    score_linear_signature,
)
from .qupath import export_cores_to_qupath_geojson, validate_qupath_geojson

__version__ = "1.1.0"

__all__ = [
    "__version__",
    "ARMS",
    "SUPPORTED",
    "DEFAULT_PHIKON2_MODEL_ID",
    "DEFAULT_PHIKON2_REVISION",
    "read_mask",
    "validated",
    "plan_sampling",
    "frozen_plan",
    "operation_plan",
    "summarize",
    "loss49",
    "oracle49",
    "ij_to_xy_mm",
    "compute_equivalent_radius_mm",
    "build_morph_repr",
    "build_color_repr",
    "compute_kernel_mmd_sq",
    "robust_z_pool",
    "combine_geom_morph_scores",
    "pick_min_tiebreak",
    "compute_kmeans_scores",
    "compute_grts_scores",
    "score_linear_signature",
    "compute_discordance_stats",
    "extract_phikon2_spot_embeddings",
    "export_cores_to_qupath_geojson",
    "validate_qupath_geojson",
]
