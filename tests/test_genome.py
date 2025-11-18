"""Tests for the Genome class."""

from __future__ import annotations

from collections import Counter

import pytest

from ai_genetic_prompt_evolution.genome import Genome
from ai_genetic_prompt_evolution.mutators import DEFAULT_MUTATORS


class TestGenome:
    """Test suite for Genome class."""

    @pytest.mark.unit
    def test_genome_creation(self, sample_genome):
        """Test basic genome creation."""
        assert isinstance(sample_genome, Genome)
        assert sample_genome.header == "You are a strict classifier."
        assert "Example 1" in sample_genome.context
        assert sample_genome.payload == "{{ROW}}"

    @pytest.mark.unit
    def test_genome_render(self, sample_genome):
        """Test genome rendering to string."""
        rendered = sample_genome.render()
        assert isinstance(rendered, str)
        assert "You are a strict classifier." in rendered
        assert "Example 1 -> A" in rendered
        assert "{{ROW}}" in rendered
        assert "Predict the class" in rendered

    @pytest.mark.unit
    def test_genome_token_len(self, sample_genome):
        """Test token length calculation."""
        token_count = sample_genome.token_len()
        assert isinstance(token_count, int)
        assert token_count > 0
        # Rough estimate for our sample
        assert 10 < token_count < 200

    @pytest.mark.unit
    def test_genome_hash(self, sample_genome):
        """Test genome hashing."""
        hash1 = sample_genome.hash()
        assert isinstance(hash1, str)
        assert len(hash1) == 10  # SHA-1 truncated to 10 chars

        # Same genome should produce same hash
        hash2 = sample_genome.hash()
        assert hash1 == hash2

    @pytest.mark.unit
    def test_genome_hash_uniqueness(self, sample_genome, minimal_genome):
        """Test that different genomes have different hashes."""
        hash1 = sample_genome.hash()
        hash2 = minimal_genome.hash()
        assert hash1 != hash2

    @pytest.mark.unit
    def test_genome_mutate(self, sample_genome, sample_mutators, empty_immunity):
        """Test genome mutation."""
        mutated = sample_genome.mutate(sample_mutators, empty_immunity)
        assert isinstance(mutated, Genome)
        # Mutation should create a new instance (frozen dataclass)
        assert mutated is not sample_genome

    @pytest.mark.unit
    def test_genome_mutate_with_immunity(self, sample_genome, sample_mutators):
        """Test mutation with immunity counter."""
        immunity = Counter({"synonym_flip": 5, "example_dropout": 3})
        mutated = sample_genome.mutate(sample_mutators, immunity)
        assert isinstance(mutated, Genome)

    @pytest.mark.unit
    def test_genome_mutate_empty_mutators(self, sample_genome, empty_immunity):
        """Test mutation with no mutators raises error."""
        with pytest.raises(ValueError, match="No mutators provided"):
            sample_genome.mutate({}, empty_immunity)

    @pytest.mark.unit
    def test_genome_copy_with(self, sample_genome):
        """Test copy_with method."""
        new_header = "You are an assistant."
        modified = sample_genome.copy_with(header=new_header)

        assert modified.header == new_header
        assert modified.context == sample_genome.context
        assert modified.payload == sample_genome.payload
        assert modified.query == sample_genome.query

    @pytest.mark.unit
    def test_genome_immutability(self, sample_genome):
        """Test that genome is immutable (frozen)."""
        with pytest.raises(Exception):  # FrozenInstanceError
            sample_genome.header = "New header"

    @pytest.mark.unit
    def test_genome_with_empty_context(self):
        """Test genome with empty context."""
        genome = Genome(
            header="Test",
            context="",
            payload="{{ROW}}",
            query="Classify",
        )
        assert genome.render()
        assert genome.token_len() > 0

    @pytest.mark.unit
    def test_multiple_mutations(self, sample_genome, sample_mutators, empty_immunity):
        """Test that multiple mutations produce different results."""
        mutations = [
            sample_genome.mutate(sample_mutators, empty_immunity)
            for _ in range(10)
        ]

        # Should have some variation (probabilistic test)
        unique_hashes = len(set(m.hash() for m in mutations))
        assert unique_hashes > 1  # At least some diversity
