"""Tests for the PromptEvolver class."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ai_genetic_prompt_evolution.evolver import PromptEvolver
from ai_genetic_prompt_evolution.genome import Genome


class TestPromptEvolver:
    """Test suite for PromptEvolver class."""

    @pytest.mark.unit
    def test_evolver_initialization(self, mock_llm_client, classes_list):
        """Test basic evolver initialization."""
        evolver = PromptEvolver(
            llm_client=mock_llm_client,
            classes=classes_list,
            max_prompt_tokens=2000,
            max_tries=20,
        )

        assert evolver.classes == classes_list
        assert evolver.max_prompt_tokens == 2000
        assert evolver.max_tries == 20
        assert evolver.fail_memory == 20  # default

    @pytest.mark.unit
    def test_evolver_invalid_max_tries(self, mock_llm_client, classes_list):
        """Test evolver with invalid max_tries."""
        with pytest.raises(ValueError, match="max_tries must be at least 1"):
            PromptEvolver(
                llm_client=mock_llm_client,
                classes=classes_list,
                max_tries=0,
            )

    @pytest.mark.unit
    def test_evolver_invalid_tokens(self, mock_llm_client, classes_list):
        """Test evolver with invalid token count."""
        with pytest.raises(ValueError, match="max_prompt_tokens must be positive"):
            PromptEvolver(
                llm_client=mock_llm_client,
                classes=classes_list,
                max_prompt_tokens=-100,
            )

    @pytest.mark.unit
    def test_evolver_empty_classes(self, mock_llm_client):
        """Test evolver with empty classes list."""
        with pytest.raises(ValueError, match="classes list cannot be empty"):
            PromptEvolver(
                llm_client=mock_llm_client,
                classes=[],
            )

    @pytest.mark.unit
    def test_post_process(self, mock_llm_client, classes_list):
        """Test post-processing of LLM responses."""
        evolver = PromptEvolver(
            llm_client=mock_llm_client,
            classes=classes_list,
        )

        # Test exact match
        assert evolver.post_process("A") == "A"
        assert evolver.post_process("B") == "B"

        # Test case insensitivity
        assert evolver.post_process("class a") == "A"
        assert evolver.post_process("The answer is B") == "B"

        # Test unknown
        assert evolver.post_process("XYZ") == "UNKNOWN"
        assert evolver.post_process("") == "UNKNOWN"

    @pytest.mark.unit
    def test_calculate_reward(self, mock_llm_client, classes_list):
        """Test reward calculation."""
        evolver = PromptEvolver(
            llm_client=mock_llm_client,
            classes=classes_list,
        )

        # Earlier attempts should have higher rewards
        assert evolver.calculate_reward(1) == 1.0
        assert evolver.calculate_reward(2) == 0.5
        assert evolver.calculate_reward(10) == 0.1

    @pytest.mark.asyncio
    @pytest.mark.unit
    async def test_classify(self, mock_llm_client, classes_list):
        """Test LLM classification."""
        evolver = PromptEvolver(
            llm_client=mock_llm_client,
            classes=classes_list,
        )

        result = await evolver.classify(
            prompt="Classify: {{ROW}}",
            row_payload="test data",
        )

        assert isinstance(result, str)
        # Mock should return something from its response list
        assert result in ["A", "B", "C", "D"]

    @pytest.mark.asyncio
    @pytest.mark.integration
    async def test_evolve_simple(
        self,
        mock_llm_client,
        classes_list,
        sample_genome,
        sample_dataframe,
    ):
        """Test basic evolution process."""
        evolver = PromptEvolver(
            llm_client=mock_llm_client,
            classes=classes_list,
            max_tries=5,
        )

        champion, rewards = await evolver.evolve(sample_genome, sample_dataframe)

        assert isinstance(champion, Genome)
        assert isinstance(rewards, list)
        assert len(rewards) == len(sample_dataframe)

    @pytest.mark.asyncio
    @pytest.mark.integration
    async def test_evolve_with_callback(
        self,
        mock_llm_client,
        classes_list,
        sample_genome,
        sample_dataframe,
    ):
        """Test evolution with progress callback."""
        callback_calls = []

        def callback(current: int, total: int) -> None:
            callback_calls.append((current, total))

        evolver = PromptEvolver(
            llm_client=mock_llm_client,
            classes=classes_list,
            max_tries=5,
        )

        await evolver.evolve(sample_genome, sample_dataframe, progress_callback=callback)

        # Should have called callback for each row
        assert len(callback_calls) == len(sample_dataframe)

    @pytest.mark.unit
    def test_evolve_invalid_dataframe(
        self,
        mock_llm_client,
        classes_list,
        sample_genome,
    ):
        """Test evolution with invalid dataframe."""
        evolver = PromptEvolver(
            llm_client=mock_llm_client,
            classes=classes_list,
        )

        # Missing required columns
        invalid_df = pd.DataFrame({"wrong_column": [1, 2, 3]})

        with pytest.raises(ValueError, match="must contain 'payload' and 'truth'"):
            import asyncio
            asyncio.run(evolver.evolve(sample_genome, invalid_df))

    @pytest.mark.unit
    def test_save_results(
        self,
        mock_llm_client,
        classes_list,
        sample_genome,
        tmp_path,
    ):
        """Test saving evolution results."""
        evolver = PromptEvolver(
            llm_client=mock_llm_client,
            classes=classes_list,
        )

        rewards = [1.0, 0.5, 0.33, 0.0]
        output_dir = tmp_path / "test_output"

        evolver.save_results(sample_genome, rewards, output_dir)

        # Check files were created
        assert (output_dir / "champion_prompt.txt").exists()
        assert (output_dir / "reward_log.csv").exists()
        assert (output_dir / "summary.txt").exists()

        # Verify content
        prompt_content = (output_dir / "champion_prompt.txt").read_text()
        assert "You are a strict classifier" in prompt_content

        # Verify CSV
        rewards_df = pd.read_csv(output_dir / "reward_log.csv")
        assert len(rewards_df) == len(rewards)

    @pytest.mark.unit
    def test_adjust_mutator_probabilities(
        self,
        mock_llm_client,
        classes_list,
        sample_mutators,
    ):
        """Test mutator probability adjustment."""
        from collections import Counter

        evolver = PromptEvolver(
            llm_client=mock_llm_client,
            classes=classes_list,
        )
        evolver.mutators = sample_mutators.copy()

        # Create failure pattern
        failures = Counter({
            "example issue": 10,
            "verb problem": 2,
        })

        original_probs = {
            name: config["p"] for name, config in evolver.mutators.items()
        }

        evolver.adjust_mutator_probabilities(failures)

        # Probabilities should still sum to 1
        total_prob = sum(config["p"] for config in evolver.mutators.values())
        assert abs(total_prob - 1.0) < 0.001  # Allow for floating point errors

    @pytest.mark.unit
    def test_adjust_mutator_empty_failures(
        self,
        mock_llm_client,
        classes_list,
        sample_mutators,
    ):
        """Test mutator adjustment with no failures."""
        from collections import Counter

        evolver = PromptEvolver(
            llm_client=mock_llm_client,
            classes=classes_list,
        )
        evolver.mutators = sample_mutators.copy()

        original_probs = {
            name: config["p"] for name, config in evolver.mutators.items()
        }

        # Should handle empty counter gracefully
        evolver.adjust_mutator_probabilities(Counter())

        # Probabilities should be unchanged
        for name, orig_prob in original_probs.items():
            assert evolver.mutators[name]["p"] == orig_prob
