"""
RouteLLM Replica - Intelligent Semantic Query Routing Package
Built by Rat Madiyar for TKS Focus Stage 2 (Build).
"""

from .core import RouteLLM, RoutingDecision
from .encoder import PromptEncoder
from .classifier import PreferenceClassifier

__version__ = "1.0.0"
__all__ = ["RouteLLM", "RoutingDecision", "PromptEncoder", "PreferenceClassifier"]
