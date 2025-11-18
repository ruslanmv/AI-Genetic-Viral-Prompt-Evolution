"""Mutation operators for prompt evolution.

This module provides various mutation strategies that can be applied to
Genome instances to create variants during the evolutionary process.
"""

from __future__ import annotations

import random
import re
from dataclasses import replace
from typing import Any, Callable, Dict

from .genome import Genome


def synonym_flip(genome: Genome) -> Genome:
    """Mutate by replacing the first verb in the query with a synonym.

    This mutation targets the action verb at the beginning of the query,
    replacing it with a semantically similar alternative. This can affect
    how the LLM interprets the task.

    Args:
        genome: The genome to mutate.

    Returns:
        A new genome with the query verb replaced.

    Example:
        >>> g = Genome("", "", "", "Predict the class")
        >>> mutated = synonym_flip(g)
        >>> mutated.query in [
        ...     "Predict the class",
        ...     "Provide the class",
        ...     "Return the class",
        ...     "Classify the class",
        ...     "Identify the class"
        ... ]
        True
    """
    verbs = ["Predict", "Provide", "Return", "Classify", "Identify"]
    new_query = re.sub(r"^\w+", random.choice(verbs), genome.query)
    return replace(genome, query=new_query)


def example_dropout(genome: Genome) -> Genome:
    """Mutate by randomly removing one example block from the context.

    Reduces the number of few-shot examples in the context. This can
    help reduce token count or test whether certain examples are necessary.

    Args:
        genome: The genome to mutate.

    Returns:
        A new genome with one context block removed. If only one block
        exists, returns the genome unchanged.

    Example:
        >>> g = Genome("", "Ex1\\n\\nEx2\\n\\nEx3", "", "")
        >>> mutated = example_dropout(g)
        >>> mutated.context.count("\\n\\n") == 1  # One less separator
        True
    """
    blocks = genome.context.split("\n\n")

    if len(blocks) > 1:
        blocks.pop(random.randrange(len(blocks)))

    new_context = "\n\n".join(blocks)
    return replace(genome, context=new_context)


def temperature_tweak(genome: Genome) -> Genome:
    """Mutate by adding or adjusting temperature parameter in the query.

    Sets the temperature to 0.0 to make the LLM more deterministic.
    If a temperature parameter already exists, it replaces it; otherwise,
    it appends the parameter to the query.

    Args:
        genome: The genome to mutate.

    Returns:
        A new genome with temperature parameter set to 0.0.

    Example:
        >>> g = Genome("", "", "", "Classify this")
        >>> mutated = temperature_tweak(g)
        >>> "temperature=0.0" in mutated.query
        True
    """
    if "temperature=" in genome.query:
        new_query = re.sub(
            r"temperature=\d+(\.\d+)?",
            "temperature=0.0",
            genome.query
        )
    else:
        new_query = f"{genome.query} temperature=0.0"

    return replace(genome, query=new_query)


def header_rephrase(genome: Genome) -> Genome:
    """Mutate by adding emphasis to the header instruction.

    Enhances the header with additional emphasis keywords to make
    the instruction more forceful.

    Args:
        genome: The genome to mutate.

    Returns:
        A new genome with an emphasized header.

    Example:
        >>> g = Genome("You are a classifier.", "", "", "")
        >>> mutated = header_rephrase(g)
        >>> "classifier" in mutated.header
        True
    """
    emphasis = ["strict", "precise", "accurate", "exact"]
    if not any(word in genome.header.lower() for word in emphasis):
        chosen_emphasis = random.choice(emphasis)
        new_header = f"You are a {chosen_emphasis} {genome.header.split('a ')[-1]}"
        return replace(genome, header=new_header)

    return genome


def context_shuffle(genome: Genome) -> Genome:
    """Mutate by shuffling the order of example blocks in the context.

    Randomizes the order of few-shot examples to test whether
    example ordering affects model performance.

    Args:
        genome: The genome to mutate.

    Returns:
        A new genome with shuffled context blocks.

    Example:
        >>> g = Genome("", "Ex1\\n\\nEx2\\n\\nEx3", "", "")
        >>> mutated = context_shuffle(g)
        >>> set(mutated.context.split("\\n\\n")) == set(g.context.split("\\n\\n"))
        True
    """
    blocks = genome.context.split("\n\n")

    if len(blocks) > 1:
        random.shuffle(blocks)

    new_context = "\n\n".join(blocks)
    return replace(genome, context=new_context)


# Default mutator configuration
DEFAULT_MUTATORS: Dict[str, Dict[str, Any]] = {
    "synonym_flip": {
        "p": 0.25,
        "fn": synonym_flip,
        "description": "Replace query verb with synonym"
    },
    "example_dropout": {
        "p": 0.30,
        "fn": example_dropout,
        "description": "Remove one context example"
    },
    "temperature_tweak": {
        "p": 0.20,
        "fn": temperature_tweak,
        "description": "Set temperature to 0.0"
    },
    "header_rephrase": {
        "p": 0.15,
        "fn": header_rephrase,
        "description": "Add emphasis to header"
    },
    "context_shuffle": {
        "p": 0.10,
        "fn": context_shuffle,
        "description": "Shuffle example order"
    },
}


def create_custom_mutator(
    name: str,
    probability: float,
    mutation_fn: Callable[[Genome], Genome],
    description: str = "",
) -> Dict[str, Any]:
    """Create a custom mutator configuration.

    Args:
        name: Unique identifier for the mutator.
        probability: Initial probability of selecting this mutator (0.0 to 1.0).
        mutation_fn: Function that takes a Genome and returns a mutated Genome.
        description: Human-readable description of what this mutator does.

    Returns:
        A mutator configuration dictionary.

    Raises:
        ValueError: If probability is not in valid range.
    """
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"Probability must be between 0.0 and 1.0, got {probability}")

    return {
        "p": probability,
        "fn": mutation_fn,
        "description": description or f"Custom mutator: {name}",
    }
