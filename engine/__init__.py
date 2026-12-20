"""hybrid-llm-engine — custom PyTorch LLM inference engine.

Combines:
  1. Speculative decoding (draft + target verification, explicit KV rollback)
  2. Attention-based dynamic KV-cache eviction
     (sinks + heavy hitters + recent window)

No ``.generate()`` anywhere — every decode step is an explicit forward pass.
"""

from .baseline import BaselineEngine
from .hybrid import HybridEngine
from .kv_eviction import KVCacheManager
from .speculative import SpeculativeEngine
from .utils import GenerationResult, RunMetrics

__all__ = [
    "BaselineEngine",
    "HybridEngine",
    "KVCacheManager",
    "SpeculativeEngine",
    "GenerationResult",
    "RunMetrics",
]

__version__ = "0.1.0"
