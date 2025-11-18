"""Tests for dataset generation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ai_genetic_prompt_evolution.dataset_generator import (
    DEFAULT_TEMPLATES,
    DatasetGenerator,
)


class TestDatasetGenerator:
    """Test suite for DatasetGenerator class."""

    @pytest.mark.unit
    def test_generator_initialization_defaults(self):
        """Test generator initialization with defaults."""
        gen = DatasetGenerator()

        assert gen.classes == ["A", "B", "C", "D"]
        assert gen.templates == DEFAULT_TEMPLATES

    @pytest.mark.unit
    def test_generator_initialization_custom(self):
        """Test generator with custom classes and templates."""
        classes = ["X", "Y"]
        templates = {
            "X": ["Template X1", "Template X2"],
            "Y": ["Template Y1", "Template Y2"],
        }

        gen = DatasetGenerator(classes=classes, templates=templates)

        assert gen.classes == classes
        assert gen.templates == templates

    @pytest.mark.unit
    def test_generator_missing_template(self):
        """Test generator with missing template for a class."""
        classes = ["A", "B", "C"]
        templates = {"A": ["Test"], "B": ["Test"]}  # Missing C

        with pytest.raises(ValueError, match="has no templates defined"):
            DatasetGenerator(classes=classes, templates=templates)

    @pytest.mark.unit
    def test_generate_basic(self):
        """Test basic dataset generation."""
        gen = DatasetGenerator()
        df = gen.generate(num_samples=100, seed=42)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 100
        assert "payload" in df.columns
        assert "truth" in df.columns

        # All truths should be valid classes
        assert set(df["truth"]) <= set(gen.classes)

    @pytest.mark.unit
    def test_generate_balanced(self):
        """Test balanced dataset generation."""
        gen = DatasetGenerator(classes=["A", "B"])
        df = gen.generate(num_samples=100, seed=42)

        counts = df["truth"].value_counts()

        # Should be roughly balanced (50 each)
        assert counts["A"] == 50
        assert counts["B"] == 50

    @pytest.mark.unit
    def test_generate_with_weights(self):
        """Test dataset generation with class weights."""
        gen = DatasetGenerator(classes=["A", "B", "C"])
        weights = {"A": 0.5, "B": 0.3, "C": 0.2}

        df = gen.generate(num_samples=100, class_weights=weights, seed=42)

        assert len(df) == 100

        counts = df["truth"].value_counts()
        # Verify approximate distribution
        assert counts["A"] == 50  # 50%
        assert counts["B"] == 30  # 30%
        assert counts["C"] == 20  # 20%

    @pytest.mark.unit
    def test_generate_invalid_weights(self):
        """Test generation with invalid class weights."""
        gen = DatasetGenerator()

        # Weights don't sum to 1
        invalid_weights = {"A": 0.5, "B": 0.3, "C": 0.3, "D": 0.1}

        with pytest.raises(ValueError, match="must sum to 1.0"):
            gen.generate(num_samples=100, class_weights=invalid_weights)

    @pytest.mark.unit
    def test_generate_invalid_samples(self):
        """Test generation with invalid sample count."""
        gen = DatasetGenerator()

        with pytest.raises(ValueError, match="num_samples must be at least 1"):
            gen.generate(num_samples=0)

        with pytest.raises(ValueError, match="num_samples must be at least 1"):
            gen.generate(num_samples=-5)

    @pytest.mark.unit
    def test_generate_reproducibility(self):
        """Test that seed ensures reproducibility."""
        gen = DatasetGenerator()

        df1 = gen.generate(num_samples=50, seed=12345)
        df2 = gen.generate(num_samples=50, seed=12345)

        # Same seed should produce same data
        pd.testing.assert_frame_equal(df1, df2)

    @pytest.mark.unit
    def test_generate_different_seeds(self):
        """Test that different seeds produce different data."""
        gen = DatasetGenerator()

        df1 = gen.generate(num_samples=50, seed=111)
        df2 = gen.generate(num_samples=50, seed=222)

        # Different seeds should produce different data
        # (at least with very high probability)
        assert not df1.equals(df2)

    @pytest.mark.unit
    def test_generate_shuffle(self):
        """Test that generated data is shuffled."""
        gen = DatasetGenerator(classes=["A", "B"])
        df = gen.generate(num_samples=100, seed=42)

        # If not shuffled, first 50 would be all one class
        # Check that classes are mixed
        first_half = df.head(50)["truth"]
        assert len(first_half.unique()) > 1  # Both classes should appear

    @pytest.mark.unit
    def test_save(self, tmp_path):
        """Test saving dataset to file."""
        gen = DatasetGenerator()
        df = gen.generate(num_samples=20, seed=42)

        output_path = tmp_path / "test_data.csv"
        gen.save(df, output_path)

        # Verify file exists
        assert output_path.exists()

        # Verify content
        loaded_df = pd.read_csv(output_path)
        pd.testing.assert_frame_equal(df, loaded_df)

    @pytest.mark.unit
    def test_default_templates_structure(self):
        """Test that default templates have correct structure."""
        assert isinstance(DEFAULT_TEMPLATES, dict)
        assert "A" in DEFAULT_TEMPLATES
        assert "B" in DEFAULT_TEMPLATES
        assert "C" in DEFAULT_TEMPLATES
        assert "D" in DEFAULT_TEMPLATES

        for class_label, templates in DEFAULT_TEMPLATES.items():
            assert isinstance(templates, list)
            assert len(templates) > 0
            # All templates should be non-empty strings
            for template in templates:
                assert isinstance(template, str)
                assert len(template) > 0

    @pytest.mark.unit
    def test_custom_templates(self):
        """Test generator with custom templates."""
        custom_templates = {
            "POSITIVE": ["Great!", "Excellent!", "Amazing!"],
            "NEGATIVE": ["Bad.", "Terrible.", "Awful."],
        }

        gen = DatasetGenerator(
            classes=["POSITIVE", "NEGATIVE"],
            templates=custom_templates,
        )

        df = gen.generate(num_samples=10, seed=42)

        # All payloads should come from custom templates
        all_templates = custom_templates["POSITIVE"] + custom_templates["NEGATIVE"]
        for payload in df["payload"]:
            assert payload in all_templates

    @pytest.mark.unit
    def test_small_sample_size(self):
        """Test generation with very small sample size."""
        gen = DatasetGenerator()
        df = gen.generate(num_samples=1, seed=42)

        assert len(df) == 1
        assert df["truth"].iloc[0] in gen.classes
