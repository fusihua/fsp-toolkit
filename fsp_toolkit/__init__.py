"""Support-safe functional spectra, editing and task-aware compression."""
from .core import Pencil, fit_safe_fsp, audit_perturbation_budget, GRID
from .editing import surgical_edit, match_kl
from .compression import fsp_protected_compress, task_sensitivity_factor, standardized_weight, weighted_factors
from .directed import batch_knowledge_edit, direct_factors
from .diagnostics import verify_gauge_invariance

__all__ = ["audit_perturbation_budget", "fit_safe_fsp", "surgical_edit",
           "fsp_protected_compress", "match_kl", "Pencil", "GRID",
           "batch_knowledge_edit", "direct_factors", "verify_gauge_invariance",
           "task_sensitivity_factor", "standardized_weight", "weighted_factors"]
__version__ = "2.2.0"
