"""Synthetic dataset generation for testing prompt evolution.

This module provides utilities to generate ground-truth classification
datasets for testing and validating the evolutionary algorithm.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


# Default data templates for different classes
DEFAULT_TEMPLATES: Dict[str, List[str]] = {
    "A": [
        "Log entry: User authentication failed. Error code: 401.",
        "System report: CPU usage is at 95%. Scaling up resources.",
        "New commit pushed to main branch. CI/CD pipeline initiated.",
        "Database query executed successfully. Latency: 45ms.",
        "Security alert: Unusual login attempt detected from new IP.",
        "Service health check passed. All endpoints responding normally.",
        "Cache invalidation triggered for user session data.",
        "API rate limit exceeded for client 192.168.1.100.",
    ],
    "B": [
        "Q4 financial report shows a 15% increase in revenue.",
        "Market analysis: consumer confidence is trending upwards.",
        "Shareholder meeting scheduled for next Tuesday to discuss acquisition.",
        "New marketing campaign to launch in the EMEA region next month.",
        "Supply chain logistics have been optimized, reducing costs by 8%.",
        "Quarterly earnings exceeded analyst expectations by 12%.",
        "Merger negotiations with competitor progressing favorably.",
        "Product line expansion into Asian markets approved by board.",
    ],
    "C": [
        "Study finds new species of deep-sea microbe near hydrothermal vents.",
        "Particle accelerator experiment confirms theoretical particle's existence.",
        "Climate model predicts a 1.5°C temperature rise by 2050.",
        "Photosynthesis rates observed to increase with higher CO2 levels.",
        "Astronomers have identified a new exoplanet within the habitable zone.",
        "DNA sequencing reveals novel gene variant linked to longevity.",
        "Quantum entanglement achieved over record distance of 1200km.",
        "Neural network successfully predicts protein folding structures.",
    ],
    "D": [
        "Literary review praises the novel's use of post-modern narrative techniques.",
        "The art exhibition features cubist paintings from the early 20th century.",
        "Symphony orchestra announces its schedule for the upcoming season.",
        "Analysis of the film highlights its groundbreaking cinematography.",
        "The poem's central theme revolves around loss and redemption.",
        "Gallery opening showcases contemporary abstract expressionism.",
        "Opera performance receives standing ovation at premiere.",
        "Novel explores themes of identity through magical realism.",
    ],
}


class DatasetGenerator:
    """Generator for synthetic classification datasets.

    Creates balanced or imbalanced datasets with configurable class
    distributions and custom data templates.

    Example:
        >>> generator = DatasetGenerator(classes=["A", "B", "C"])
        >>> df = generator.generate(num_samples=100)
        >>> df.shape
        (100, 2)
        >>> set(df.columns)
        {'payload', 'truth'}
    """

    def __init__(
        self,
        classes: Optional[List[str]] = None,
        templates: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        """Initialize the dataset generator.

        Args:
            classes: List of class labels. If None, uses ["A", "B", "C", "D"].
            templates: Custom templates mapping class labels to text examples.
                If None, uses DEFAULT_TEMPLATES.

        Raises:
            ValueError: If classes and templates have mismatched keys.
        """
        self.classes = classes if classes is not None else ["A", "B", "C", "D"]
        self.templates = templates if templates is not None else DEFAULT_TEMPLATES

        # Validate that all classes have templates
        for class_label in self.classes:
            if class_label not in self.templates:
                raise ValueError(
                    f"Class '{class_label}' has no templates defined"
                )

    def generate(
        self,
        num_samples: int = 200,
        class_weights: Optional[Dict[str, float]] = None,
        seed: Optional[int] = None,
    ) -> pd.DataFrame:
        """Generate a synthetic classification dataset.

        Args:
            num_samples: Total number of samples to generate.
            class_weights: Optional weights for each class (for imbalanced datasets).
                Should sum to 1.0. If None, generates balanced dataset.
            seed: Random seed for reproducibility.

        Returns:
            DataFrame with 'payload' and 'truth' columns.

        Raises:
            ValueError: If num_samples is invalid or weights don't sum to 1.

        Example:
            >>> gen = DatasetGenerator()
            >>> df = gen.generate(num_samples=50, seed=42)
            >>> len(df)
            50
            >>> df['truth'].value_counts().min() >= 10  # Roughly balanced
            True
        """
        if num_samples < 1:
            raise ValueError("num_samples must be at least 1")

        if seed is not None:
            random.seed(seed)

        # Handle class distribution
        if class_weights is not None:
            if not abs(sum(class_weights.values()) - 1.0) < 1e-6:
                raise ValueError("class_weights must sum to 1.0")

            # Generate samples according to weights
            samples_per_class = {
                cls: int(num_samples * weight)
                for cls, weight in class_weights.items()
            }
            # Adjust for rounding errors
            total_assigned = sum(samples_per_class.values())
            if total_assigned < num_samples:
                # Assign remaining samples to first class
                samples_per_class[self.classes[0]] += num_samples - total_assigned
        else:
            # Balanced dataset
            samples_per_class = {
                cls: num_samples // len(self.classes)
                for cls in self.classes
            }
            # Distribute remainder
            remainder = num_samples % len(self.classes)
            for i in range(remainder):
                samples_per_class[self.classes[i]] += 1

        # Generate data
        payloads: List[str] = []
        truths: List[str] = []

        for class_label, count in samples_per_class.items():
            for _ in range(count):
                payload = random.choice(self.templates[class_label])
                payloads.append(payload)
                truths.append(class_label)

        # Shuffle to avoid class ordering
        combined = list(zip(payloads, truths))
        random.shuffle(combined)
        payloads, truths = zip(*combined) if combined else ([], [])

        return pd.DataFrame({
            "payload": payloads,
            "truth": truths,
        })

    def save(
        self,
        dataframe: pd.DataFrame,
        output_path: Path,
    ) -> None:
        """Save generated dataset to CSV file.

        Args:
            dataframe: The generated dataset.
            output_path: Path where CSV should be saved.

        Raises:
            IOError: If file cannot be written.
        """
        try:
            dataframe.to_csv(output_path, index=False)
            print(f"✓ Successfully saved dataset to '{output_path}'")
            print(f"  Total samples: {len(dataframe)}")
            print(f"  Class distribution:")
            for class_label, count in dataframe["truth"].value_counts().items():
                percentage = (count / len(dataframe)) * 100
                print(f"    {class_label}: {count} ({percentage:.1f}%)")
        except Exception as e:
            raise IOError(f"Failed to save dataset: {e}") from e


def generate_cli() -> None:
    """Command-line interface for dataset generation."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate synthetic classification datasets for prompt evolution"
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="my_data.csv",
        help="Output CSV file path (default: my_data.csv)",
    )
    parser.add_argument(
        "--samples",
        "-n",
        type=int,
        default=200,
        help="Number of samples to generate (default: 200)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=["A", "B", "C", "D"],
        help="Class labels (default: A B C D)",
    )

    args = parser.parse_args()

    print(f"Generating {args.samples} samples...")

    generator = DatasetGenerator(classes=args.classes)
    df = generator.generate(num_samples=args.samples, seed=args.seed)

    output_path = Path(args.output)
    generator.save(df, output_path)

    print("\nPreview of generated data:")
    print(df.head(10))


if __name__ == "__main__":
    generate_cli()
