"""
Tier 2 — strategic & tactical concepts.

Two interchangeable backends behind one interface (base.ConceptExtractor):
    * hardcoded/  exact rules on python-chess bitboards
    * svm/        linear SVM probes on NNUE hidden-layer activations
Select at runtime with factory.get_extractor(name).
"""

from .base import ConceptExtractor
from .concept_delta import compute_concept_delta, diff_reports
from .concept_prioritizer import prioritize
from .factory import BACKENDS, get_extractor

__all__ = ["ConceptExtractor", "compute_concept_delta", "diff_reports",
           "prioritize", "get_extractor", "BACKENDS"]
