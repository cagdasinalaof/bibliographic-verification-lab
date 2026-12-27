"""Offline public synthetic BVL comparator; no model or network access."""
from .benchmark_v2 import COMPARATOR_V1, COMPARATOR_V2, reference_versioned, compile_v2_cases
__all__ = ['COMPARATOR_V1', 'COMPARATOR_V2', 'reference_versioned', 'compile_v2_cases']
