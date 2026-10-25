import os
import numpy as np
from typing import Tuple, Optional
from sklearn.linear_model import LogisticRegression

class PreferenceClassifier:
    """
    Preference-based scoring engine replicating RouteLLM's Matrix Factorization / Linear Classifier.
    Predicts P(Strong Wins) given a prompt embedding vector e.
    
    Formula:
        z = dot(w, e) + b
        P(Strong Wins) = 1 / (1 + exp(-z))
    """
    def __init__(self, weights_path: Optional[str] = None):
        self.weights: Optional[np.ndarray] = None
        self.bias: float = 0.0
        self.is_fitted: bool = False

        if weights_path and os.path.exists(weights_path):
            self.load_weights(weights_path)

    def fit_from_anchors(self, encoder) -> None:
        """
        Calibrate classifier weights using high-confidence semantic anchors representing
        clear-cut strong-preference tasks vs. weak-preference tasks.
        """
        print("[PreferenceClassifier] Calibrating preference weights from semantic anchor clusters...")
        
        strong_anchors = [
            "Implement Dijkstra's shortest path algorithm in C++ with priority queue",
            "Prove that the square root of 2 is irrational using proof by contradiction",
            "Analyze the missense mutation of TP53 gene in oncogenesis",
            "Write a lock-free concurrent ring buffer in Rust with atomic operations",
            "Derive the backpropagation gradient equations for softmax cross-entropy loss",
            "Solve the partial differential equation for heat dissipation with Dirichlet boundary conditions",
            "Design a distributed consensus mechanism resilient to network partitions and Byzantine faults",
            "Explain quantum error correction using surface codes and stabilizer formalism",
            "Debug race condition in Go multithreaded channel consumer",
            "Evaluate relativistic frame dragging in Kerr black hole metric"
        ]

        weak_anchors = [
            "Fix typo and grammar in this sentence: yesterday I goed home",
            "Translate hello how are you into Spanish and French",
            "Convert this JSON data to YAML format",
            "Summarize this news article in 3 bullet points",
            "What is the capital city of France?",
            "Format this list of names alphabetically: Bob, Alice, David",
            "Write a polite email asking for meeting reschedule",
            "List 5 synonyms for the word happy",
            "Convert 100 degrees Celsius to Fahrenheit",
            "Extract all email addresses from this paragraph"
        ]

        X_strong, _ = encoder.encode_batch(strong_anchors)
        X_weak, _ = encoder.encode_batch(weak_anchors)

        X = np.vstack([X_strong, X_weak])
        y = np.array([1] * len(strong_anchors) + [0] * len(weak_anchors))

        clf = LogisticRegression(C=1.0, max_iter=1000)
        clf.fit(X, y)

        self.weights = clf.coef_[0]
        self.bias = float(clf.intercept_[0])
        self.is_fitted = True

        print(f"[PreferenceClassifier] Calibration complete. Bias: {self.bias:.4f}, Weight Norm: {np.linalg.norm(self.weights):.4f}")

    def predict_win_probability(self, embedding: np.ndarray) -> float:
        """
        Computes the calibrated scalar probability P(Strong Wins) in [0.0, 1.0].
        """
        if not self.is_fitted:
            raise RuntimeError("Classifier has not been calibrated or loaded with weights.")

        z = np.dot(self.weights, embedding) + self.bias
        # Clip z to prevent numerical overflow in exp
        z = np.clip(z, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        return float(p)

    def save_weights(self, path: str) -> None:
        np.savez(path, weights=self.weights, bias=self.bias)
        print(f"[PreferenceClassifier] Saved weights to {path}")

    def load_weights(self, path: str) -> None:
        data = np.load(path)
        self.weights = data['weights']
        self.bias = float(data['bias'])
        self.is_fitted = True
        print(f"[PreferenceClassifier] Loaded weights from {path}")
