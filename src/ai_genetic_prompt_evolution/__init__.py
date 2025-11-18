"""AI Genetic Viral Prompt Evolution.

A production-ready genetic algorithm framework for automated LLM prompt optimization.
This package implements evolutionary strategies to discover optimal prompts through
iterative mutation, selection, and fitness evaluation.

Author: Ruslan Magana
Website: https://ruslanmv.com
License: Apache 2.0
"""

from importlib.metadata import PackageNotFoundError, version

from .evolver import PromptEvolver
from .genome import Genome

try:
    __version__ = version("ai-genetic-prompt-evolution")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = [
    "Genome",
    "PromptEvolver",
    "__version__",
]
