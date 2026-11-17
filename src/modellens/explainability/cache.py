"""In-memory cache for expensive local attribution vectors."""
from typing import Dict, List, Optional
from .base import AttributionResult

class AttributionCache:
    """Caches attribution results keyed by sample identifier or index."""
    def __init__(self):
        self._cache: Dict[str, AttributionResult] = {}

    def get(self, key: str) -> Optional[AttributionResult]:
        return self._cache.get(key)

    def put(self, key: str, result: AttributionResult):
        self._cache[key] = result

    def clear(self):
        self._cache.clear()
