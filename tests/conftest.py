"""Pytest configuration and shared fixtures.

This module provides common fixtures and configuration for the test suite.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict

import pandas as pd
import pytest

from ai_genetic_prompt_evolution.genome import Genome
from ai_genetic_prompt_evolution.mutators import DEFAULT_MUTATORS


@pytest.fixture
def sample_genome() -> Genome:
    """Create a sample genome for testing."""
    return Genome(
        header="You are a strict classifier.",
        context="Example 1 -> A\nExample 2 -> B\nExample 3 -> C",
        payload="{{ROW}}",
        query="Predict the class for: {{ROW}}",
    )


@pytest.fixture
def minimal_genome() -> Genome:
    """Create a minimal genome for testing."""
    return Genome(
        header="Classify.",
        context="",
        payload="{{ROW}}",
        query="Class: {{ROW}}",
    )


@pytest.fixture
def sample_mutators() -> Dict[str, Dict[str, Any]]:
    """Create a copy of default mutators for testing."""
    return DEFAULT_MUTATORS.copy()


@pytest.fixture
def empty_immunity() -> Counter:
    """Create an empty immunity counter."""
    return Counter()


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    """Create a sample dataset for testing."""
    return pd.DataFrame({
        "payload": [
            "System log entry 401",
            "Q4 revenue increased 15%",
            "New exoplanet discovered",
            "Symphony concert tonight",
        ],
        "truth": ["A", "B", "C", "D"],
    })


@pytest.fixture
def mock_llm_client():
    """Create a mock LLM client for testing."""
    class MockLLMClient:
        def __init__(self):
            self.call_count = 0
            self.responses = ["A", "B", "C", "D"]

        async def predict(self, prompt: str) -> str:
            response = self.responses[self.call_count % len(self.responses)]
            self.call_count += 1
            return response

    return MockLLMClient()


@pytest.fixture
def classes_list() -> list:
    """Standard list of classes for testing."""
    return ["A", "B", "C", "D"]
