"""Genome representation for prompt evolution.

This module defines the Genome dataclass which represents a prompt as a genetic
entity that can be mutated and evolved.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Counter as CounterType, Dict

import numpy as np
import tiktoken

if TYPE_CHECKING:
    from collections import Counter


# Global tokenizer for estimating prompt length
_ENCODER = tiktoken.encoding_for_model("gpt-3.5-turbo")


@dataclass(frozen=True)
class Genome:
    """Represents a prompt as an evolvable genome.

    A Genome consists of four main components that together form a complete
    LLM prompt:
    - header: System-level instructions
    - context: Few-shot examples or additional context
    - payload: Placeholder for the actual input data
    - query: The specific question or task description

    Attributes:
        header: System instruction or role definition for the LLM.
        context: Additional context, examples, or background information.
        payload: Template placeholder for dynamic input data.
        query: The actual query or task to be performed.

    Example:
        >>> genome = Genome(
        ...     header="You are a classifier.",
        ...     context="Example 1 -> A\\nExample 2 -> B",
        ...     payload="{{ROW}}",
        ...     query="Classify: {{ROW}}"
        ... )
        >>> print(genome.render())
        You are a classifier.
        <BLANKLINE>
        Example 1 -> A
        Example 2 -> B
        <BLANKLINE>
        {{ROW}}
        <BLANKLINE>
        Classify: {{ROW}}
    """

    header: str
    context: str
    payload: str
    query: str

    def render(self) -> str:
        """Render the genome as a complete prompt string.

        Returns:
            The full prompt created by joining all genome components
            with double newlines.
        """
        return "\n\n".join([self.header, self.context, self.payload, self.query])

    def token_len(self) -> int:
        """Calculate the approximate token count of the rendered prompt.

        Uses the tiktoken library with GPT-3.5-turbo encoding as a
        reasonable approximation for various LLM models.

        Returns:
            Estimated number of tokens in the rendered prompt.
        """
        return len(_ENCODER.encode(self.render()))

    def mutate(
        self,
        mutators: Dict[str, Dict[str, Any]],
        immunity: CounterType[str],
    ) -> Genome:
        """Apply a mutation operator to create a new genome variant.

        Selects a mutation operator probabilistically, with probabilities
        adjusted based on the immunity counter. Operators that have led
        to failures are penalized via exponential decay.

        Args:
            mutators: Dictionary mapping operator names to their configuration.
                Each config must contain 'p' (probability) and 'fn' (function).
            immunity: Counter tracking failure frequencies for each operator.
                Higher counts reduce the probability of selecting that operator.

        Returns:
            A new Genome instance with the mutation applied.

        Raises:
            ValueError: If no mutators are provided or probabilities sum to zero.
        """
        if not mutators:
            raise ValueError("No mutators provided for mutation")

        ops, probs = zip(*[(k, v["p"]) for k, v in mutators.items()])
        probs_array = np.array(probs, dtype=float)

        # Apply immunity penalty: operators with more failures get lower probability
        for i, op in enumerate(ops):
            probs_array[i] *= 0.5 ** immunity.get(op, 0)

        # Normalize probabilities
        prob_sum = probs_array.sum()
        if prob_sum == 0:
            raise ValueError("All mutation probabilities reduced to zero by immunity")

        probs_array /= prob_sum

        # Select and apply mutation operator
        selected_op = np.random.choice(ops, p=probs_array)
        mutation_fn = mutators[selected_op]["fn"]

        return mutation_fn(self)

    def hash(self) -> str:
        """Generate a unique hash identifier for this genome.

        Uses SHA-1 hashing on the rendered prompt to create a short,
        human-readable identifier useful for tracking and logging.

        Returns:
            A 10-character hexadecimal hash string.
        """
        return hashlib.sha1(self.render().encode()).hexdigest()[:10]

    def copy_with(self, **kwargs: Any) -> Genome:
        """Create a copy of this genome with specified fields updated.

        Args:
            **kwargs: Field names and their new values.

        Returns:
            A new Genome instance with updated fields.
        """
        return replace(self, **kwargs)
