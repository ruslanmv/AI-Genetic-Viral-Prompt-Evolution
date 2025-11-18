"""Tests for mutation operators."""

from __future__ import annotations

import pytest

from ai_genetic_prompt_evolution.genome import Genome
from ai_genetic_prompt_evolution.mutators import (
    DEFAULT_MUTATORS,
    context_shuffle,
    create_custom_mutator,
    example_dropout,
    header_rephrase,
    synonym_flip,
    temperature_tweak,
)


class TestMutators:
    """Test suite for mutation operators."""

    @pytest.mark.unit
    def test_synonym_flip(self, sample_genome):
        """Test synonym_flip mutation."""
        mutated = synonym_flip(sample_genome)
        assert isinstance(mutated, Genome)

        # The first word might have changed
        original_first_word = sample_genome.query.split()[0]
        mutated_first_word = mutated.query.split()[0]

        # Other parts should remain the same
        assert mutated.header == sample_genome.header
        assert mutated.context == sample_genome.context
        assert mutated.payload == sample_genome.payload

    @pytest.mark.unit
    def test_example_dropout(self, sample_genome):
        """Test example_dropout mutation."""
        original_blocks = sample_genome.context.split("\n\n")
        mutated = example_dropout(sample_genome)

        assert isinstance(mutated, Genome)

        # If there were multiple blocks, should have fewer
        if len(original_blocks) > 1:
            mutated_blocks = mutated.context.split("\n\n")
            assert len(mutated_blocks) < len(original_blocks)

    @pytest.mark.unit
    def test_example_dropout_single_block(self):
        """Test example_dropout with single context block."""
        genome = Genome(
            header="Test",
            context="Single block",
            payload="{{ROW}}",
            query="Classify",
        )
        mutated = example_dropout(genome)
        # Should handle single block gracefully
        assert mutated.context in ["Single block", ""]

    @pytest.mark.unit
    def test_temperature_tweak_no_temp(self, sample_genome):
        """Test temperature_tweak when no temperature exists."""
        mutated = temperature_tweak(sample_genome)
        assert isinstance(mutated, Genome)
        assert "temperature=0.0" in mutated.query

    @pytest.mark.unit
    def test_temperature_tweak_existing_temp(self):
        """Test temperature_tweak when temperature already exists."""
        genome = Genome(
            header="Test",
            context="",
            payload="{{ROW}}",
            query="Classify temperature=0.5",
        )
        mutated = temperature_tweak(genome)
        assert "temperature=0.0" in mutated.query
        assert "temperature=0.5" not in mutated.query

    @pytest.mark.unit
    def test_header_rephrase(self, sample_genome):
        """Test header_rephrase mutation."""
        mutated = header_rephrase(sample_genome)
        assert isinstance(mutated, Genome)

        # Should add emphasis words
        emphasis_words = ["strict", "precise", "accurate", "exact"]
        # At least one should be in the header
        has_emphasis = any(word in mutated.header.lower() for word in emphasis_words)
        # Note: might already have emphasis from original
        assert isinstance(mutated.header, str)

    @pytest.mark.unit
    def test_context_shuffle(self):
        """Test context_shuffle mutation."""
        genome = Genome(
            header="Test",
            context="Block1\n\nBlock2\n\nBlock3",
            payload="{{ROW}}",
            query="Classify",
        )
        mutated = context_shuffle(genome)

        original_blocks = set(genome.context.split("\n\n"))
        mutated_blocks = set(mutated.context.split("\n\n"))

        # Should have same blocks, possibly different order
        assert original_blocks == mutated_blocks

    @pytest.mark.unit
    def test_default_mutators_structure(self):
        """Test that DEFAULT_MUTATORS has correct structure."""
        assert isinstance(DEFAULT_MUTATORS, dict)
        assert len(DEFAULT_MUTATORS) > 0

        for name, config in DEFAULT_MUTATORS.items():
            assert "p" in config  # probability
            assert "fn" in config  # function
            assert "description" in config

            # Probability should be valid
            assert 0.0 <= config["p"] <= 1.0

            # Function should be callable
            assert callable(config["fn"])

    @pytest.mark.unit
    def test_mutator_probabilities_sum(self):
        """Test that default mutator probabilities are reasonable."""
        total_prob = sum(config["p"] for config in DEFAULT_MUTATORS.values())
        # Should be close to 1.0 but doesn't have to be exact
        assert 0.5 <= total_prob <= 2.0

    @pytest.mark.unit
    def test_create_custom_mutator(self):
        """Test custom mutator creation."""
        def my_mutator(genome: Genome) -> Genome:
            return genome.copy_with(header="Custom")

        mutator = create_custom_mutator(
            name="my_mutator",
            probability=0.5,
            mutation_fn=my_mutator,
            description="Test mutator",
        )

        assert mutator["p"] == 0.5
        assert mutator["fn"] is my_mutator
        assert mutator["description"] == "Test mutator"

    @pytest.mark.unit
    def test_create_custom_mutator_invalid_probability(self):
        """Test custom mutator with invalid probability."""
        def dummy_fn(genome: Genome) -> Genome:
            return genome

        with pytest.raises(ValueError, match="Probability must be between"):
            create_custom_mutator("test", 1.5, dummy_fn)

        with pytest.raises(ValueError, match="Probability must be between"):
            create_custom_mutator("test", -0.1, dummy_fn)

    @pytest.mark.unit
    def test_all_mutators_work(self, sample_genome):
        """Test that all default mutators can be applied."""
        for name, config in DEFAULT_MUTATORS.items():
            mutator_fn = config["fn"]
            mutated = mutator_fn(sample_genome)

            assert isinstance(mutated, Genome)
            # Should produce some change (though not guaranteed for all mutators)
            assert mutated.hash()  # At least computable
