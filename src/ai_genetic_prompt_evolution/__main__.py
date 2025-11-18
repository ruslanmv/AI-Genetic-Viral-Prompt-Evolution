"""Command-line interface for AI Genetic Prompt Evolution.

This module provides the main CLI entry point for running prompt evolution
experiments with IBM Watsonx.ai or other LLM providers.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import tomllib
from pathlib import Path
from typing import Optional

import pandas as pd

from . import __version__
from .evolver import PromptEvolver
from .genome import Genome
from .watsonx_client import WatsonxClient

logger = logging.getLogger(__name__)


def load_config(config_path: Path) -> dict:
    """Load configuration from TOML file.

    Args:
        config_path: Path to the TOML configuration file.

    Returns:
        Dictionary containing configuration parameters.

    Raises:
        FileNotFoundError: If config file doesn't exist.
        ValueError: If config file is invalid.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    try:
        with open(config_path, "rb") as f:
            config = tomllib.load(f)
        logger.info(f"Loaded configuration from {config_path}")
        return config
    except Exception as e:
        raise ValueError(f"Invalid TOML config file: {e}") from e


def validate_dataset(df: pd.DataFrame) -> None:
    """Validate that dataset has required structure.

    Args:
        df: DataFrame to validate.

    Raises:
        ValueError: If dataset structure is invalid.
    """
    if "payload" not in df.columns:
        raise ValueError("Dataset must have 'payload' column")
    if "truth" not in df.columns:
        raise ValueError("Dataset must have 'truth' column")
    if len(df) == 0:
        raise ValueError("Dataset is empty")

    logger.info(f"Dataset validated: {len(df)} rows, {df['truth'].nunique()} classes")


async def run_evolution(
    dataset_path: Path,
    config_path: Path,
    output_dir: Optional[Path] = None,
    env_file: Optional[Path] = None,
) -> None:
    """Run the prompt evolution process.

    Args:
        dataset_path: Path to CSV dataset file.
        config_path: Path to TOML configuration file.
        output_dir: Directory to save results. If None, uses 'evolution_out'.
        env_file: Path to .env file with API credentials.

    Raises:
        FileNotFoundError: If dataset or config file not found.
        ValueError: If configuration or dataset is invalid.
    """
    # Load configuration
    config = load_config(config_path)

    # Load and validate dataset
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    df = pd.read_csv(dataset_path)
    validate_dataset(df)

    # Initialize Watsonx client
    logger.info("Initializing Watsonx client...")
    client = WatsonxClient(
        env_file=str(env_file) if env_file else None,
        rate_limit=8,
    )

    # Create seed genome from config
    seed_genome = Genome(
        header=config["genome"]["header"],
        context=config["genome"]["context"],
        payload="{{ROW}}",
        query=config["genome"]["query"],
    )

    logger.info(f"Seed genome: {seed_genome.hash()}")
    logger.info(f"Initial token count: {seed_genome.token_len()}")

    # Initialize evolver
    evolver = PromptEvolver(
        llm_client=client,
        classes=config["data"]["classes"],
        max_prompt_tokens=config["evolver"]["max_prompt_tokens"],
        max_tries=config["evolver"]["max_tries"],
        fail_memory=config["evolver"]["fail_memory"],
    )

    # Run evolution
    logger.info("Starting evolution process...")

    def progress_callback(current: int, total: int) -> None:
        """Print progress updates."""
        percentage = (current / total) * 100
        print(f"Progress: {current}/{total} ({percentage:.1f}%)", end="\r")

    champion, rewards = await evolver.evolve(
        seed_genome,
        df,
        progress_callback=progress_callback,
    )

    print()  # New line after progress
    logger.info("Evolution complete!")

    # Save results
    if output_dir is None:
        output_dir = Path("evolution_out")

    evolver.save_results(champion, rewards, output_dir)

    # Print summary
    total_reward = sum(rewards)
    avg_reward = total_reward / len(rewards) if rewards else 0
    success_rate = sum(1 for r in rewards if r > 0) / len(rewards) if rewards else 0

    print("\n" + "=" * 60)
    print("EVOLUTION SUMMARY")
    print("=" * 60)
    print(f"Champion Hash:      {champion.hash()}")
    print(f"Total Reward:       {total_reward:.2f}")
    print(f"Average Reward:     {avg_reward:.4f}")
    print(f"Success Rate:       {success_rate:.1%}")
    print(f"Final Token Count:  {champion.token_len()}")
    print(f"Results saved to:   {output_dir}")
    print("=" * 60)


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="AI Genetic Viral Prompt Evolution - Automated LLM Prompt Optimization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with default config
  python -m ai_genetic_prompt_evolution --dataset data.csv

  # Specify custom config and output directory
  python -m ai_genetic_prompt_evolution --dataset data.csv \\
      --config my_config.toml --output results/

  # Use custom .env file for credentials
  python -m ai_genetic_prompt_evolution --dataset data.csv \\
      --env-file /path/to/.env

For more information, visit: https://ruslanmv.com
        """,
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to ground-truth CSV dataset (must have 'payload' and 'truth' columns)",
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config_watsonx.toml"),
        help="Path to TOML configuration file (default: config_watsonx.toml)",
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="Output directory for results (default: evolution_out)",
    )

    parser.add_argument(
        "--env-file",
        type=Path,
        help="Path to .env file with API credentials (default: .env in current directory)",
    )

    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"AI Genetic Prompt Evolution v{__version__}",
    )

    args = parser.parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Run evolution
    try:
        asyncio.run(
            run_evolution(
                dataset_path=args.dataset,
                config_path=args.config,
                output_dir=args.output,
                env_file=args.env_file,
            )
        )
    except KeyboardInterrupt:
        logger.info("Evolution interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Evolution failed: {e}", exc_info=args.verbose)
        sys.exit(1)


if __name__ == "__main__":
    main()
