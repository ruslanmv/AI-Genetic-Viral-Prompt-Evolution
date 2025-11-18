"""Core evolutionary prompt optimization engine.

This module implements the main genetic algorithm for evolving LLM prompts
through iterative mutation, fitness evaluation, and selection.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
from dotenv import load_dotenv

from .genome import Genome
from .mutators import DEFAULT_MUTATORS

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class PromptEvolver:
    """Genetic algorithm engine for automated prompt optimization.

    This class implements an evolutionary strategy to discover optimal
    LLM prompts through iterative mutation and fitness-based selection.
    It uses an adaptive mutation strategy that learns from failures.

    Attributes:
        llm_client: The LLM client for making predictions.
        classes: List of valid classification labels.
        max_prompt_tokens: Maximum allowed token count for prompts.
        max_tries: Maximum attempts per data row before giving up.
        fail_memory: Number of consecutive failures before adapting strategy.
        mutators: Dictionary of available mutation operators.
        semaphore: Rate limiter for API calls.

    Example:
        >>> evolver = PromptEvolver(
        ...     llm_client=my_client,
        ...     classes=["A", "B", "C"],
        ...     max_prompt_tokens=2000,
        ...     max_tries=20
        ... )
        >>> seed_genome = Genome(...)
        >>> champion, rewards = await evolver.evolve(seed_genome, dataframe)
    """

    def __init__(
        self,
        llm_client: Any,
        classes: List[str],
        max_prompt_tokens: int = 2000,
        max_tries: int = 20,
        fail_memory: int = 20,
        mutators: Optional[Dict[str, Dict[str, Any]]] = None,
        rate_limit: int = 8,
    ) -> None:
        """Initialize the prompt evolver.

        Args:
            llm_client: Client object for LLM inference (must have async methods).
            classes: List of valid classification labels.
            max_prompt_tokens: Maximum token count allowed for prompts.
            max_tries: Maximum number of mutation attempts per data sample.
            fail_memory: Consecutive failures threshold for strategy adaptation.
            mutators: Custom mutator configuration. Uses DEFAULT_MUTATORS if None.
            rate_limit: Maximum concurrent API requests.

        Raises:
            ValueError: If parameters are invalid.
        """
        if max_tries < 1:
            raise ValueError("max_tries must be at least 1")
        if max_prompt_tokens < 1:
            raise ValueError("max_prompt_tokens must be positive")
        if fail_memory < 1:
            raise ValueError("fail_memory must be positive")
        if not classes:
            raise ValueError("classes list cannot be empty")

        self.llm_client = llm_client
        self.classes = classes
        self.max_prompt_tokens = max_prompt_tokens
        self.max_tries = max_tries
        self.fail_memory = fail_memory
        self.mutators = mutators if mutators is not None else DEFAULT_MUTATORS.copy()
        self.semaphore = asyncio.Semaphore(rate_limit)

        logger.info(
            f"Initialized PromptEvolver with {len(self.mutators)} mutators, "
            f"max_tries={max_tries}, rate_limit={rate_limit}"
        )

    async def classify(self, prompt: str, row_payload: str) -> str:
        """Send a classification request to the LLM.

        Args:
            prompt: The full prompt template.
            row_payload: The actual data to classify.

        Returns:
            The raw response from the LLM.
        """
        full_prompt = prompt.replace("{{ROW}}", row_payload)

        async with self.semaphore:
            try:
                response = await self.llm_client.predict(full_prompt)
                return response.strip()
            except Exception as e:
                logger.error(f"LLM prediction error: {e}")
                return ""

    def post_process(self, raw_response: str) -> str:
        """Extract the predicted class from raw LLM output.

        Searches for any valid class label in the response (case-insensitive).

        Args:
            raw_response: Raw text response from the LLM.

        Returns:
            The extracted class label, or "UNKNOWN" if no valid class found.
        """
        raw_lower = raw_response.lower()

        for class_label in self.classes:
            if class_label.lower() in raw_lower:
                return class_label

        return "UNKNOWN"

    async def diagnose_failure(
        self,
        predicted: str,
        truth: str,
        prompt: str,
    ) -> str:
        """Diagnose why a prediction failed.

        Uses the LLM to generate a brief explanation of the failure.
        This helps the adaptive mutation strategy learn from mistakes.

        Args:
            predicted: What the model predicted.
            truth: The correct answer.
            prompt: The prompt that was used.

        Returns:
            A brief failure diagnosis string.
        """
        diagnostic_prompt = (
            f"You produced: {predicted}\n"
            f"Correct answer: {truth}\n"
            f"Provide the main reason for failure in 5 words or less."
        )

        try:
            async with self.semaphore:
                diagnosis = await self.llm_client.predict(diagnostic_prompt)
                return diagnosis.strip() or "unknown_cause"
        except Exception as e:
            logger.error(f"Diagnosis error: {e}")
            return "unknown_cause"

    def calculate_reward(self, attempt: int) -> float:
        """Calculate fitness reward based on attempt number.

        Earlier successes receive higher rewards. This encourages
        finding prompts that work quickly.

        Args:
            attempt: The attempt number (1-indexed).

        Returns:
            Reward value between 0 and 1.
        """
        return 1.0 / attempt

    def adjust_mutator_probabilities(self, failure_reasons: Counter) -> None:
        """Adapt mutation strategy based on failure patterns.

        Analyzes the failure reasons and reduces the probability of
        mutation operators that correlate with failures.

        Args:
            failure_reasons: Counter of failure diagnosis strings.
        """
        if not failure_reasons:
            return

        total_failures = sum(failure_reasons.values())
        logger.info(f"Adjusting mutators based on {total_failures} failures")

        for reason, count in failure_reasons.items():
            # Map failure reasons to related mutators (simple heuristic)
            related_ops = []

            if "example" in reason.lower():
                related_ops.append("example_dropout")
            if "verb" in reason.lower() or "action" in reason.lower():
                related_ops.append("synonym_flip")
            if "temperature" in reason.lower() or "random" in reason.lower():
                related_ops.append("temperature_tweak")

            # If a failure reason is highly correlated, penalize related operators
            correlation = count / total_failures
            if correlation >= 0.6:
                for op in related_ops:
                    if op in self.mutators:
                        self.mutators[op]["p"] *= 0.5
                        logger.info(
                            f"Reduced probability of '{op}' due to "
                            f"failure pattern: {reason}"
                        )

        # Renormalize probabilities
        total_prob = sum(v["p"] for v in self.mutators.values())
        if total_prob > 0:
            for mutator_config in self.mutators.values():
                mutator_config["p"] /= total_prob

    async def evolve(
        self,
        seed: Genome,
        dataframe: pd.DataFrame,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[Genome, List[float]]:
        """Execute the evolutionary algorithm to find an optimal prompt.

        Iterates through the dataset, testing and mutating prompts based
        on their performance. Implements an adaptive strategy that learns
        from failure patterns.

        Args:
            seed: Initial genome (prompt template) to start evolution from.
            dataframe: Dataset with 'payload' and 'truth' columns.
            progress_callback: Optional callback function(current, total) for
                progress reporting.

        Returns:
            A tuple of (champion_genome, reward_history).
            - champion_genome: The best-performing genome discovered.
            - reward_history: List of rewards earned for each data sample.

        Raises:
            ValueError: If dataframe is missing required columns.
        """
        if "payload" not in dataframe.columns or "truth" not in dataframe.columns:
            raise ValueError("DataFrame must contain 'payload' and 'truth' columns")

        logger.info(f"Starting evolution with {len(dataframe)} samples")

        champion = seed
        current_genome = seed
        rewards: List[float] = []
        immunity = Counter()
        consecutive_failures = 0

        for idx, row in dataframe.iterrows():
            row_num = idx + 1
            logger.info(f"Processing row {row_num}/{len(dataframe)}")

            if progress_callback:
                progress_callback(row_num, len(dataframe))

            # Try to classify this row with up to max_tries attempts
            for attempt in range(1, self.max_tries + 1):
                raw_prediction = await self.classify(
                    current_genome.render(),
                    row["payload"]
                )
                prediction = self.post_process(raw_prediction)

                # Success: reward and move to next row
                if prediction == row["truth"]:
                    reward = self.calculate_reward(attempt)
                    rewards.append(reward)
                    consecutive_failures = 0
                    champion = current_genome
                    logger.info(
                        f"✓ Row {row_num} solved in {attempt} attempt(s), "
                        f"reward={reward:.4f}"
                    )
                    break

                # Failure: diagnose and mutate
                consecutive_failures += 1
                failure_reason = await self.diagnose_failure(
                    prediction,
                    row["truth"],
                    current_genome.render()
                )
                immunity[failure_reason] += 1

                logger.debug(
                    f"✗ Attempt {attempt} failed: {prediction} != {row['truth']} "
                    f"(reason: {failure_reason})"
                )

                # Mutate the genome
                current_genome = current_genome.mutate(self.mutators, immunity)

                # Ensure token count constraint
                while current_genome.token_len() > self.max_prompt_tokens:
                    current_genome = current_genome.mutate(self.mutators, immunity)

                # Adaptive strategy: adjust after many failures
                if consecutive_failures >= self.fail_memory:
                    logger.warning(
                        f"Reached {consecutive_failures} consecutive failures. "
                        f"Adapting mutation strategy..."
                    )
                    self.adjust_mutator_probabilities(immunity)
                    immunity.clear()
                    consecutive_failures = 0
                    break

            else:
                # Exhausted all attempts without success
                rewards.append(0.0)
                logger.warning(f"Row {row_num} failed after {self.max_tries} attempts")

        total_reward = sum(rewards)
        logger.info(
            f"Evolution complete. Champion hash: {champion.hash()}, "
            f"Total reward: {total_reward:.2f}"
        )

        return champion, rewards

    def save_results(
        self,
        champion: Genome,
        rewards: List[float],
        output_dir: Path,
    ) -> None:
        """Save evolution results to disk.

        Args:
            champion: The best genome discovered.
            rewards: List of rewards from evolution.
            output_dir: Directory to save results to.
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save champion prompt
        prompt_file = output_dir / "champion_prompt.txt"
        prompt_file.write_text(champion.render())
        logger.info(f"Saved champion prompt to {prompt_file}")

        # Save reward log
        reward_file = output_dir / "reward_log.csv"
        pd.DataFrame({"reward": rewards}).to_csv(reward_file, index=False)
        logger.info(f"Saved reward log to {reward_file}")

        # Save summary
        summary_file = output_dir / "summary.txt"
        summary = (
            f"Champion Hash: {champion.hash()}\n"
            f"Total Reward: {sum(rewards):.2f}\n"
            f"Average Reward: {sum(rewards) / len(rewards):.4f}\n"
            f"Success Rate: {sum(1 for r in rewards if r > 0) / len(rewards):.2%}\n"
        )
        summary_file.write_text(summary)
        logger.info(f"Saved summary to {summary_file}")
