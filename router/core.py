import time
from dataclasses import dataclass
from typing import Dict, Any, Optional
import numpy as np

from .encoder import PromptEncoder
from .classifier import PreferenceClassifier

@dataclass
class RoutingDecision:
    prompt: str
    selected_tier: str       # "strong" or "weak"
    selected_model: str      # e.g., "gpt-4o" vs "gpt-4o-mini"
    win_probability: float   # P(Strong > Weak)
    threshold: float
    router_latency_ms: float
    estimated_cost_usd: float
    baseline_cost_usd: float # cost if sent to 100% strong model
    savings_percent: float

class RouteLLM:
    """
    Main Gateway Proxy: Coordinates embedding generation, preference evaluation,
    threshold comparison, and model dispatch.
    """
    # Industry standard pricing per 1M tokens (Blended avg assuming 500 token IO)
    STRONG_COST_PER_CALL = 0.0050   # ~$5.00 / 1k queries on GPT-4o
    WEAK_COST_PER_CALL   = 0.0002   # ~$0.20 / 1k queries on GPT-4o-mini

    def __init__(
        self,
        threshold: float = 0.55,
        strong_model_name: str = "gpt-4o",
        weak_model_name: str = "gpt-4o-mini",
        weights_path: Optional[str] = None
    ):
        self.threshold = threshold
        self.strong_model_name = strong_model_name
        self.weak_model_name = weak_model_name

        self.encoder = PromptEncoder()
        self.classifier = PreferenceClassifier(weights_path=weights_path)

        if not self.classifier.is_fitted:
            self.classifier.fit_from_anchors(self.encoder)

    def route(self, prompt: str, override_threshold: Optional[float] = None) -> RoutingDecision:
        """
        Evaluates prompt difficulty and makes an automated routing decision.
        """
        tau = override_threshold if override_threshold is not None else self.threshold

        t0 = time.perf_counter()
        embedding, encoder_ms = self.encoder.encode(prompt)
        
        tc0 = time.perf_counter()
        p_strong = self.classifier.predict_win_probability(embedding)
        classifier_ms = (time.perf_counter() - tc0) * 1000

        total_router_latency_ms = (time.perf_counter() - t0) * 1000

        if p_strong >= tau:
            selected_tier = "strong"
            selected_model = self.strong_model_name
            call_cost = self.STRONG_COST_PER_CALL
        else:
            selected_tier = "weak"
            selected_model = self.weak_model_name
            call_cost = self.WEAK_COST_PER_CALL

        baseline_cost = self.STRONG_COST_PER_CALL
        savings = ((baseline_cost - call_cost) / baseline_cost) * 100.0

        return RoutingDecision(
            prompt=prompt,
            selected_tier=selected_tier,
            selected_model=selected_model,
            win_probability=round(p_strong, 4),
            threshold=tau,
            router_latency_ms=round(total_router_latency_ms, 2),
            estimated_cost_usd=round(call_cost, 6),
            baseline_cost_usd=round(baseline_cost, 6),
            savings_percent=round(savings, 2)
        )
