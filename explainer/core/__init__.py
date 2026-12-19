"""Core orchestration: dossier building, move parsing, dialogue routing."""

from .dialogue_manager import DialogueManager
from .dossier_builder import DossierBuilder

__all__ = ["DialogueManager", "DossierBuilder"]
