import time
import numpy as np
from typing import Tuple, List, Union

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModel

class PromptEncoder:
    """
    High-speed bi-encoder module for converting raw prompts into dense vector embeddings.
    Uses 'all-MiniLM-L6-v2' (384-dimensional space).
    Supports both sentence-transformers and native HuggingFace transformers as fallback.
    """
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._cache = {}
        t0 = time.perf_counter()

        if HAS_SENTENCE_TRANSFORMERS:
            print(f"[PromptEncoder] Initializing bi-encoder via sentence-transformers...")
            self.backend = "sentence-transformers"
            self.model = SentenceTransformer(model_name)
        else:
            print(f"[PromptEncoder] sentence-transformers not found in this environment.")
            print(f"[PromptEncoder] Fallback: Initializing native HuggingFace transformers...")
            self.backend = "transformers"
            self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name).to(self.device)
            self.model.eval()

        load_time = (time.perf_counter() - t0) * 1000
        print(f"[PromptEncoder] Model ({self.backend}) ready in {load_time:.2f} ms.")

    def _mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output[0] # First element contains all token embeddings
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    def encode(self, prompt: str) -> Tuple[np.ndarray, float]:
        """
        Encodes a single prompt string into a normalized 384-dim numpy array.
        """
        if prompt in self._cache:
            return self._cache[prompt], 0.05

        t0 = time.perf_counter()

        if self.backend == "sentence-transformers":
            embedding = self.model.encode(
                prompt,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False
            )
        else:
            import torch
            import torch.nn.functional as F
            encoded_input = self.tokenizer(prompt, padding=True, truncation=True, return_tensors='pt').to(self.device)
            with torch.no_grad():
                model_output = self.model(**encoded_input)
            sentence_embeddings = self._mean_pooling(model_output, encoded_input['attention_mask'])
            sentence_embeddings = F.normalize(sentence_embeddings, p=2, dim=1)
            embedding = sentence_embeddings.cpu().numpy()[0]

        latency_ms = (time.perf_counter() - t0) * 1000

        if len(self._cache) < 1000:
            self._cache[prompt] = embedding

        return embedding, latency_ms

    def encode_batch(self, prompts: List[str]) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()

        if self.backend == "sentence-transformers":
            embeddings = self.model.encode(
                prompts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False
            )
        else:
            import torch
            import torch.nn.functional as F
            encoded_input = self.tokenizer(prompts, padding=True, truncation=True, return_tensors='pt').to(self.device)
            with torch.no_grad():
                model_output = self.model(**encoded_input)
            sentence_embeddings = self._mean_pooling(model_output, encoded_input['attention_mask'])
            sentence_embeddings = F.normalize(sentence_embeddings, p=2, dim=1)
            embeddings = sentence_embeddings.cpu().numpy()

        latency_ms = (time.perf_counter() - t0) * 1000
        return embeddings, latency_ms
