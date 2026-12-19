"""
factory.py — runtime selection of the concept backend.

    get_extractor("hardcoded")  -> HardcodedConceptExtractor
    get_extractor("svm_lc0")    -> SVMConceptExtractor using Lc0 10x128 probes
    get_extractor("svm_nnue")   -> SVMConceptExtractor using NNUE probes
    get_extractor("svm")        -> defaults to svm_lc0 if trained, else svm_nnue

main.py exposes this as `--concept-backend {hardcoded,svm_lc0,svm_nnue,svm}`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..config import SVM_LC0_PROBES_PATH, SVM_NNUE_PROBES_PATH
from .base import ConceptExtractor

BACKENDS = ("hardcoded", "svm_lc0", "svm_nnue", "svm")


def get_extractor(backend: str, probes_path: Optional[Path] = None) -> ConceptExtractor:
    backend = backend.lower()
    if backend == "hardcoded":
        from .hardcoded import HardcodedConceptExtractor
        return HardcodedConceptExtractor()

    if backend == "svm_nnue":
        from .svm.extractor import SVMConceptExtractor
        return SVMConceptExtractor(probes_path or SVM_NNUE_PROBES_PATH, name="svm_nnue")

    if backend == "svm_lc0":
        from .svm.extractor import SVMConceptExtractor
        return SVMConceptExtractor(probes_path or SVM_LC0_PROBES_PATH, name="svm_lc0")

    if backend == "svm":
        from .svm.extractor import SVMConceptExtractor
        if probes_path is not None:
            return SVMConceptExtractor(probes_path)
        if SVM_LC0_PROBES_PATH.is_file():
            return SVMConceptExtractor(SVM_LC0_PROBES_PATH, name="svm_lc0")
        return SVMConceptExtractor(SVM_NNUE_PROBES_PATH, name="svm_nnue")

    raise ValueError(f"Unknown concept backend {backend!r}; choose from {BACKENDS}")
