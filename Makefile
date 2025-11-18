# Makefile for AI Genetic Viral Prompt Evolution
# Author: Ruslan Magana (https://ruslanmv.com)
# License: Apache 2.0
#
# This Makefile provides automation for development tasks using 'uv' (astral-sh)
# for package management. All targets are self-documenting via 'make help'.

.PHONY: help
help: ## Show this help message
	@echo "AI Genetic Viral Prompt Evolution - Development Commands"
	@echo "========================================================="
	@echo ""
	@echo "Usage: make [target]"
	@echo ""
	@echo "Available targets:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "Author: Ruslan Magana (ruslanmv.com)"

.PHONY: check-uv
check-uv: ## Check if uv is installed
	@command -v uv >/dev/null 2>&1 || { \
		echo "Error: 'uv' is not installed."; \
		echo "Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh"; \
		exit 1; \
	}

.PHONY: install
install: check-uv ## Install package and dependencies using uv
	@echo "Installing package with uv..."
	uv sync --all-extras
	@echo "✓ Installation complete!"

.PHONY: install-prod
install-prod: check-uv ## Install production dependencies only
	@echo "Installing production dependencies with uv..."
	uv sync
	@echo "✓ Production installation complete!"

.PHONY: install-dev
install-dev: check-uv ## Install development dependencies
	@echo "Installing development dependencies with uv..."
	uv sync --extra dev
	@echo "✓ Development installation complete!"

.PHONY: update
update: check-uv ## Update all dependencies to latest versions
	@echo "Updating dependencies..."
	uv lock --upgrade
	uv sync
	@echo "✓ Dependencies updated!"

.PHONY: lint
lint: ## Run all linters (ruff, black, isort, mypy)
	@echo "Running linters..."
	@echo "→ Ruff check..."
	uv run ruff check src/ tests/
	@echo "→ Black check..."
	uv run black --check src/ tests/
	@echo "→ isort check..."
	uv run isort --check-only src/ tests/
	@echo "→ MyPy type checking..."
	uv run mypy src/
	@echo "✓ All linters passed!"

.PHONY: format
format: ## Auto-format code with black, isort, and ruff
	@echo "Formatting code..."
	@echo "→ isort..."
	uv run isort src/ tests/
	@echo "→ Black..."
	uv run black src/ tests/
	@echo "→ Ruff fix..."
	uv run ruff check --fix src/ tests/
	@echo "✓ Code formatted!"

.PHONY: type-check
type-check: ## Run type checking with mypy
	@echo "Running type checks..."
	uv run mypy src/
	@echo "✓ Type checking complete!"

.PHONY: test
test: ## Run test suite with pytest
	@echo "Running tests..."
	uv run pytest
	@echo "✓ Tests complete!"

.PHONY: test-cov
test-cov: ## Run tests with coverage report
	@echo "Running tests with coverage..."
	uv run pytest --cov=src/ai_genetic_prompt_evolution \
		--cov-report=term-missing \
		--cov-report=html \
		--cov-report=xml
	@echo "✓ Coverage report generated in htmlcov/"

.PHONY: test-unit
test-unit: ## Run unit tests only
	@echo "Running unit tests..."
	uv run pytest -m unit
	@echo "✓ Unit tests complete!"

.PHONY: test-integration
test-integration: ## Run integration tests only
	@echo "Running integration tests..."
	uv run pytest -m integration
	@echo "✓ Integration tests complete!"

.PHONY: test-watch
test-watch: ## Run tests in watch mode
	@echo "Running tests in watch mode..."
	uv run pytest-watch

.PHONY: clean
clean: ## Remove build artifacts, cache files, and generated files
	@echo "Cleaning up..."
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info
	rm -rf .eggs/
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf .ruff_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	rm -rf coverage.xml
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*.coverage" -delete
	find . -type d -name "*.egg" -exec rm -rf {} + 2>/dev/null || true
	@echo "✓ Cleanup complete!"

.PHONY: clean-all
clean-all: clean ## Remove all generated files including virtual environment
	@echo "Removing virtual environment..."
	rm -rf .venv/
	rm -rf venv/
	rm -rf uv.lock
	@echo "✓ Complete cleanup done!"

.PHONY: build
build: clean ## Build distribution packages
	@echo "Building distribution packages..."
	uv build
	@echo "✓ Build complete! Packages in dist/"

.PHONY: publish-test
publish-test: build ## Publish package to TestPyPI
	@echo "Publishing to TestPyPI..."
	uv publish --repository testpypi
	@echo "✓ Published to TestPyPI!"

.PHONY: publish
publish: build ## Publish package to PyPI
	@echo "Publishing to PyPI..."
	@read -p "Are you sure you want to publish to PyPI? [y/N] " -n 1 -r; \
	echo; \
	if [[ $$REPLY =~ ^[Yy]$$ ]]; then \
		uv publish; \
		echo "✓ Published to PyPI!"; \
	else \
		echo "Aborted."; \
	fi

.PHONY: generate-dataset
generate-dataset: ## Generate sample dataset for testing
	@echo "Generating sample dataset..."
	uv run generate-evolution-dataset --samples 200 --output my_data.csv
	@echo "✓ Dataset generated: my_data.csv"

.PHONY: run-example
run-example: ## Run example evolution with sample dataset
	@echo "Running example evolution..."
	@if [ ! -f my_data.csv ]; then \
		echo "Generating sample dataset first..."; \
		$(MAKE) generate-dataset; \
	fi
	@if [ ! -f .env ]; then \
		echo "Warning: .env file not found. Copy .env.template and configure it."; \
		exit 1; \
	fi
	uv run ai-genetic-prompt-evolution --dataset my_data.csv --config config_watsonx.toml
	@echo "✓ Evolution complete! Check evolution_out/ for results."

.PHONY: setup-dev
setup-dev: install-dev ## Setup development environment
	@echo "Setting up development environment..."
	@if [ ! -f .env ]; then \
		cp .env.template .env; \
		echo "Created .env from template. Please configure your API keys."; \
	fi
	uv run pre-commit install 2>/dev/null || echo "Note: pre-commit not installed"
	@echo "✓ Development environment ready!"

.PHONY: verify
verify: lint test ## Run all verification checks (lint + test)
	@echo "✓ All verification checks passed!"

.PHONY: ci
ci: install-dev verify ## Run CI pipeline locally
	@echo "✓ CI pipeline complete!"

.PHONY: docs
docs: ## Build documentation (if available)
	@echo "Building documentation..."
	@echo "Note: Documentation build not yet configured"

.PHONY: shell
shell: ## Open a shell in the uv environment
	@echo "Opening shell in uv environment..."
	uv run python

.PHONY: info
info: ## Show project information
	@echo "AI Genetic Viral Prompt Evolution"
	@echo "=================================="
	@echo "Author:  Ruslan Magana"
	@echo "Website: https://ruslanmv.com"
	@echo "License: Apache 2.0"
	@echo ""
	@echo "Python version:"
	@python --version 2>/dev/null || echo "  Python not found"
	@echo ""
	@echo "UV version:"
	@uv --version 2>/dev/null || echo "  UV not installed"
	@echo ""
	@echo "Installed package version:"
	@uv run python -c "import ai_genetic_prompt_evolution; print(f'  v{ai_genetic_prompt_evolution.__version__}')" 2>/dev/null || echo "  Not installed"

.PHONY: lock
lock: check-uv ## Generate/update uv.lock file
	@echo "Generating lock file..."
	uv lock
	@echo "✓ Lock file updated!"

# Default target
.DEFAULT_GOAL := help
