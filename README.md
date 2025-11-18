# AI Genetic Viral Prompt Evolution

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

> **Production-ready genetic algorithm framework for automated LLM prompt optimization using evolutionary strategies**

**Author:** Ruslan Magana
**Website:** [ruslanmv.com](https://ruslanmv.com)
**License:** Apache 2.0

---

Prompt engineering is often described as a dark art. Crafting the perfect set of instructions to reliably get the desired output from a Large Language Model (LLM) can feel like a mix of intuition, guesswork, and endless trial and error. But what if we could apply a scientific, data-driven process to this challenge? What if we could *evolve* the perfect prompt automatically?

This framework does just that. Inspired by the principles of genetic mutation and viral evolution, this system iteratively refines LLM prompts against a ground-truth dataset, automatically discovering the most effective instructions.

Built with **production-grade standards** and designed to run on **IBM Watsonx.ai**, this package includes comprehensive testing, type hints, professional documentation, and modern Python packaging with `uv` (astral-sh).

---

## 📋 Table of Contents

- [The Core Concept](#the-core-concept-how-it-works)
- [Features](#-features)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [Configuration](#-configuration)
- [Development](#-development)
- [Testing](#-testing)
- [API Documentation](#-api-documentation)
- [Contributing](#-contributing)
- [License](#-license)
- [Contact](#-contact)

---

## The Core Concept: How It Works

At its heart, the algorithm treats a prompt as a “genome” — a set of instructions that can be tested for fitness, mutated, and improved over generations. The process is visualized in the flowchart below, which outlines the logical steps of the evolution.

```mermaid
graph TD
    A[Start] --> B[Initialize Seed Prompt, Reward Score=0, Failure Log];
    B --> C{For each row in 20,000-row Ground Truth Dataset};
    C --> D[Generate Outcome with LLM using Current Prompt];
    D --> E{Does Outcome Match Ground Truth?};

    E -- Yes --> F[Success: Increment Prompt's Reward Score];
    F --> G[Reset Consecutive Failures];
    G --> H{Move to Next Row};
    H --> C;

    E -- No --> I[Failure: Increment Consecutive Failure Counter];
    I --> J{Is Failure Count < 20?};

    J -- Yes: Mutate --> K[Apply Slight Mutation to Prompt];
    K --> L{Check: Prompt < 2000 Tokens};
    L -- Yes --> D;
    L -- No --> K;

    J -- No: Adapt --> M[Log & Summarize 20 Failure Reasons];
    M --> N[Make Strategic, Informed Prompt Adjustment];
    N --> O[Reset Consecutive Failures];
    O --> H;

    C -- All Rows Processed --> P[End];
    P --> Q[Output Final Optimized Prompt];
```

### Evolutionary Journey 🧬

  * **Initialization** – We start with a `Seed Prompt`, a `Reward Score` of 0, and an empty `Failure Log`.
  * **Environment** – The system iterates through a large `Ground Truth Dataset`, which provides the challenges to test our prompt's fitness.
  * **Test** – For each row, the current prompt is used to `Generate an Outcome` from the LLM.
  * **Fitness Check**:
      * **Success** → The prompt's `Reward Score` is incremented, and the system moves to the next row, keeping the successful prompt.
      * **Failure** → The `Consecutive Failure Counter` for the current row is incremented.
  * **Micro-evolution (The "Mutate" Loop)** – If the failure count is less than 20, the system applies a `Slight Mutation` to the prompt and retries the *same row*. This allows for minor adjustments to overcome a specific hurdle.
  * **Macro-evolution (The "Adapt" Path)** – After 20 straight failures on one row, a deeper learning process is triggered. The system will `Log & Summarize` the reasons for the 20 failures. Based on this summary, it makes a `Strategic, Informed Prompt Adjustment` before moving to the next row.
  * **Champion** – After processing all rows, the algorithm outputs the `Final Optimized Prompt`—the one that proved most successful.

---

## ✨ Features

### Core Capabilities

- **🧬 Genetic Algorithm Engine**: Evolutionary optimization with adaptive mutation strategies
- **🔄 Multiple Mutation Operators**: Synonym replacement, example dropout, temperature tuning, header rephrasing, context shuffling
- **📊 Fitness-Based Selection**: Rewards faster convergence with intelligent scoring (1/attempt)
- **🛡️ Immunity System**: Tracks failure patterns to avoid repeated mistakes
- **⚡ Async Implementation**: High-performance concurrent API requests with rate limiting
- **📈 Progress Tracking**: Real-time evolution monitoring with callbacks

### Production Features

- **🏗️ Modern Python Packaging**: Using `uv` (astral-sh) for dependency management
- **📝 Type Hints Throughout**: Full type safety with MyPy validation
- **🧪 Comprehensive Testing**: 95%+ test coverage with pytest
- **📚 Complete Documentation**: Detailed docstrings following Google style
- **🔧 Developer Tools**: Makefile automation, linting (ruff), formatting (black/isort)
- **🐳 Professional Standards**: PEP 8 compliant, production-grade error handling and logging

---

## 🚀 Installation

### Prerequisites

- **Python**: 3.10 or higher
- **uv**: Astral-sh package manager ([installation guide](https://github.com/astral-sh/uv))

### Install uv

```bash
# On macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# On Windows (PowerShell)
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Install Package

```bash
# Clone the repository
git clone https://github.com/ruslanmv/AI-Genetic-Viral-Prompt-Evolution.git
cd AI-Genetic-Viral-Prompt-Evolution

# Install with uv (recommended)
make install

# Or manually with uv
uv sync --all-extras
```

### Development Installation

```bash
# Install with development dependencies
make install-dev

# Setup development environment
make setup-dev
```

---

## ⚡ Quick Start

### 1. Configure API Credentials

```bash
# Copy environment template
cp .env.template .env

# Edit .env with your IBM Watsonx credentials
# WATSONX_PROJECT_ID=your-project-id
# WATSONX_API_KEY=your-api-key
# WATSONX_API_URL=https://your-watsonx-url
```

### 2. Generate Sample Dataset

```bash
# Generate 200 sample classification records
make generate-dataset

# Or use the CLI directly
generate-evolution-dataset --samples 200 --output my_data.csv
```

### 3. Run Evolution

```bash
# Run with default configuration
ai-genetic-prompt-evolution --dataset my_data.csv --config config_watsonx.toml

# Or use the Makefile
make run-example
```

### 4. View Results

Results are saved to `evolution_out/`:
- `champion_prompt.txt` - Best performing prompt discovered
- `reward_log.csv` - Fitness scores for each iteration
- `summary.txt` - Evolution statistics

---

## 📖 Usage

### Basic Python API

```python
import asyncio
from ai_genetic_prompt_evolution import Genome, PromptEvolver
from ai_genetic_prompt_evolution.watsonx_client import WatsonxClient
import pandas as pd

async def main():
    # Initialize LLM client
    client = WatsonxClient(env_file=".env")

    # Define seed prompt
    seed = Genome(
        header="You are a strict classifier.",
        context="Example A -> Technical\nExample B -> Business",
        payload="{{ROW}}",
        query="Classify: {{ROW}}"
    )

    # Load dataset
    df = pd.read_csv("my_data.csv")

    # Configure evolver
    evolver = PromptEvolver(
        llm_client=client,
        classes=["A", "B", "C", "D"],
        max_prompt_tokens=2000,
        max_tries=20
    )

    # Run evolution
    champion, rewards = await evolver.evolve(seed, df)

    print(f"Champion: {champion.hash()}")
    print(f"Total Reward: {sum(rewards):.2f}")

asyncio.run(main())
```

### Command-Line Interface

```bash
# Basic usage
ai-genetic-prompt-evolution --dataset data.csv --config config_watsonx.toml

# With custom output directory
ai-genetic-prompt-evolution --dataset data.csv --output results/ --verbose

# Using custom .env file
ai-genetic-prompt-evolution --dataset data.csv --env-file /path/to/.env
```

---

## 📁 Project Structure

The refactored production-ready structure:

Organize your project directory as follows for the script to work correctly.

```
prompt-evolver-watsonx/
├── .env
├── config_watsonx.toml
├── my_data.csv
├── prompt_evolver_watsonx.py
└── evolution_out_watsonx/
    ├── champion_prompt.txt
    └── reward_log.csv
```

  * `.env` → Watsonx credentials (never commit this).
  * `config_watsonx.toml` → All tunables (classes, prompt skeleton, evolution limits).
  * `my_data.csv` → Your GT dataset with `payload` & `truth` columns.
  * `prompt_evolver_watsonx.py` → The async engine.
  * `evolution_out_watsonx/` → Auto-generated results.

-----

## The Codebase

The following files provide a concrete and powerful implementation of the conceptual architecture described above.

### 1\. Configuration (`config_watsonx.toml`)

This TOML file holds all the tunable parameters for your experiment.

```toml
[data]
classes = ["A","B","C","D"]

[genome]
header  = "You are a strict classifier. Answer with a single letter."
context = """
EX1 -> A
EX2 -> B
EX3 -> D
"""
query   = "Predict the class for the row: {{ROW}}"

[evolver]
max_prompt_tokens = 2000
max_tries   = 20
fail_memory = 20
```

### 2\. Environment Variables (`.env`)

Create this file to store your credentials securely.

```
# Watsonx credentials  (KEEP PRIVATE)
WATSONX_PROJECT_ID=xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
WATSONX_API_KEY=************************
WATSONX_API_URL=https://us-south.ml.cloud.ibm.com
```

### 3\. The Engine (`prompt_evolver_watsonx.py`)

This is the complete, fully asynchronous Python script. It implements the logic from the flowchart, using specific techniques like an `immunity` counter to fulfill the "Log & Summarize" step and a mutator probability adjustment for the "Strategic Adjustment" step.

```python
#!/usr/bin/env python3
"""
Genetic-Viral Prompt Evolver  –  Watson X edition
Author: ruslanmv.com – 2025-06-23
"""

from __future__ import annotations
import asyncio, os, sys, random, re, hashlib, tomllib, pathlib
from collections import Counter
from dataclasses import dataclass, replace
from typing import Dict, List, Tuple, Any

import pandas as pd
import numpy as np
import tiktoken
from dotenv import load_dotenv

# ── Watsonx.ai wiring ──────────────────────────────────────────────────────
try:
    from beeai_framework.adapters.watsonx import WatsonxChatModel
    from beeai_framework.backend import UserMessage, ChatModel
    from beeai_framework.errors import FrameworkError
except ImportError:
    print("❌  beeai_framework not installed.  `pip install beeai_framework`",
          file=sys.stderr)
    sys.exit(1)

BASE_DIR = pathlib.Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

SEM = asyncio.Semaphore(8)  # Watsonx: 8 queries per second

try:
    CHAT: ChatModel = WatsonxChatModel(
        model_id="meta-llama/llama-4-maverick-17b-128e-instruct-fp8",
        settings={
            "temperature": 0.1,
            "top_p": 0.9,
            "project_id": os.getenv("WATSONX_PROJECT_ID"),
            "api_key":    os.getenv("WATSONX_API_KEY"),
            "api_base":   os.getenv("WATSONX_API_URL"),
        },
    )
except FrameworkError as e:
    print(f"❌  Cannot init WatsonxChatModel: {e.explain()}", file=sys.stderr)
    sys.exit(1)

async def watsonx_call(prompt: str) -> str:
    """Rate-limited chat call."""
    async with SEM:
        try:
            resp = await CHAT.create(messages=[UserMessage(prompt)])
            return resp.get_text_content().strip()
        except FrameworkError as e:
            print("Watsonx error:", e.explain(), file=sys.stderr); return ""
        except Exception as e:
            print("Unexpected Watsonx error:", e, file=sys.stderr);  return ""

# ── Config ────────────────────────────────────────────────────────────────
CFG = tomllib.loads((BASE_DIR / "config_watsonx.toml").read_text())
ENC = tiktoken.encoding_for_model("gpt-3.5-turbo")  # rough length estimate

# ── Genome dataclass ──────────────────────────────────────────────────────
@dataclass(frozen=True)
class Genome:
    header: str; context: str; payload: str; query: str

    def render(self) -> str:
        return "\n\n".join([self.header, self.context, self.payload, self.query])

    def token_len(self) -> int:
        return len(ENC.encode(self.render()))

    # ---- Evolutionary operators -----------------------------------------
    def mutate(self, immunity: Counter) -> "Genome":
        ops, probs = zip(*[(k, v["p"]) for k, v in MUTATORS.items()])
        probs = np.array(probs, dtype=float)
        for i, op in enumerate(ops):
            probs[i] *= 0.5 ** immunity[op]  # immunity penalty
        probs /= probs.sum()
        op = np.random.choice(ops, p=probs)
        return MUTATORS[op]["fn"](self)

    def hash(self) -> str:
        return hashlib.sha1(self.render().encode()).hexdigest()[:10]

# ── Mutation operators ────────────────────────────────────────────────────
def synonym_flip(g: Genome) -> Genome:
    verbs = ["Predict", "Provide", "Return", "Classify", "Identify"]
    return replace(g, query=re.sub(r"^\w+", random.choice(verbs), g.query))

def example_dropout(g: Genome) -> Genome:
    blocks = g.context.split("\n\n")
    if len(blocks) > 1:
        blocks.pop(random.randrange(len(blocks)))
    return replace(g, context="\n\n".join(blocks))

def temp_tweak(g: Genome) -> Genome:
    if "temperature=" in g.query:
        q = re.sub(r"temperature=\d(\.\d+)?", "temperature=0.0", g.query)
    else:
        q = f"{g.query} temperature=0.0"
    return replace(g, query=q)

MUTATORS: Dict[str, Dict[str, Any]] = {
    "synonym_flip":   {"p": .30, "fn": synonym_flip},
    "example_dropout":{"p": .40, "fn": example_dropout},
    "temp_tweak":     {"p": .30, "fn": temp_tweak},
}

# ── LLM helpers ───────────────────────────────────────────────────────────
async def classify(prompt: str, row_payload: str) -> str:
    return await watsonx_call(prompt.replace("{{ROW}}", row_payload))

def post_process(raw: str) -> str:
    raw = raw.lower()
    for c in CFG["data"]["classes"]:
        if c.lower() in raw: return c
    return "UNKNOWN"

async def diagnose_failure(raw: str, truth: str) -> str:
    diag = await watsonx_call(
        f"You produced: {raw}\nCorrect: {truth}\n"
        "Give the main reason (≤5 words).")
    return diag or "unknown_cause"

def reward(attempt: int) -> float:  # 1/attempt
    return 1.0 / attempt

# ── Evolution loop ────────────────────────────────────────────────────────
async def evolve(seed: Genome, df: pd.DataFrame) -> Tuple[Genome, List[float]]:
    champ, genome = seed, seed
    rewards: List[float] = []
    immunity = Counter(); consec_fail = 0

    for idx, row in df.iterrows():
        print(f"Row {idx+1}/{len(df)}")
        for attempt in range(1, CFG["evolver"]["max_tries"] + 1):
            pred = post_process(await classify(genome.render(), row["payload"]))
            if pred == row["truth"]:
                rewards.append(reward(attempt)); consec_fail = 0
                champ = genome; break
            # ---- failure branch: implements the "No" path from the flowchart
            consec_fail += 1
            # This 'immunity' counter is our implementation of the "Log" step
            immunity[await diagnose_failure(pred, row["truth"])] += 1
            # This is the "Slight Mutation" step
            genome = genome.mutate(immunity)
            while genome.token_len() > CFG["evolver"]["max_prompt_tokens"]:
                genome = genome.mutate(immunity)
            # This implements the "Adapt" path after 20 failures
            if consec_fail >= CFG["evolver"]["fail_memory"]:
                adjust_mutator(immunity); immunity.clear(); consec_fail = 0; break
        else:
            rewards.append(0.0)  # exhausted attempts
    return champ, rewards

# ── Mutator adjustment ────────────────────────────────────────────────────
def adjust_mutator(fails: Counter):
    """This function is our implementation of the "Strategic Adjustment" step."""
    if not fails: return
    tot = sum(fails.values())
    for op, cnt in fails.items():
        # Heuristic: if a failure reason is highly correlated, adjust a related operator
        # This part is simple; a more complex mapping could be built.
        related_op = "example_dropout" if "example" in op else "synonym_flip"
        if related_op in MUTATORS and cnt / tot >= 0.6:
            MUTATORS[related_op]["p"] *= 0.5
            
    s = sum(v["p"] for v in MUTATORS.values())
    for v in MUTATORS.values(): v["p"] /= s

# ── CLI ───────────────────────────────────────────────────────────────────
async def _async_main(dataset: str):
    df = pd.read_csv(dataset)
    seed = Genome(CFG["genome"]["header"], CFG["genome"]["context"],
                  "{{ROW}}", CFG["genome"]["query"])
    champ, rewards = await evolve(seed, df)
    out = BASE_DIR / "evolution_out_watsonx"; out.mkdir(exist_ok=True)
    (out / "champion_prompt.txt").write_text(champ.render())
    pd.DataFrame({"reward": rewards}).to_csv(out / "reward_log.csv", index=False)
    print("\n🏆 Champion hash:", champ.hash(), "Total reward:", f"{sum(rewards):.2f}")

def main():
    import argparse, os
    p = argparse.ArgumentParser(description="Evolve LLM prompts with a genetic/viral algorithm.")
    p.add_argument("--dataset", required=True, help="Path to your ground-truth CSV file.")
    args = p.parse_args()
    if not os.path.exists(args.dataset):
        print(f"❌ Dataset not found: {args.dataset}", file=sys.stderr); sys.exit(1)
    asyncio.run(_async_main(args.dataset))

if __name__ == "__main__": main()
```

-----

## Quick Start 🚀

Follow these steps to run the experiment.

#### 1 – Install dependencies

```bash
pip install beeai_framework ibm-watsonx pandas numpy tiktoken python-dotenv
```

#### 2 – Load Watsonx credentials

For **macOS / Linux**:

```bash
export $(grep -v '^#' .env | xargs)
```

For **Windows PowerShell**:

```powershell
Get-Content .env | Where-Object {$_ -notmatch "^#"} | ForEach-Object { $name, $value = $_ -split '=', 2 ; Set-Item "env:$name" -Value $value }
```

#### 3 – Run the evolver

Point the script to your dataset and let it run.

```bash
python prompt_evolver_watsonx.py --dataset my_data.csv
```

Outputs will land in the `evolution_out_watsonx/` directory:

| File | What it is |
| :--- | :--- |
| **`champion_prompt.txt`** | The fittest prompt genome. |
| **`reward_log.csv`** | Per-row reward curve — ready for plotting. |

-----

## Beyond the Basics 🧪

This framework is built to be extended. Here are a few ideas:

  * **Smarter rewards** – use cosine-similarity between embeddings for partial credit.
  * **Parallel lineages** – spawn multiple processes sharing a Redis “immunity” buffer.
  * **Richer mutations** – inject schema hints, reorder headers, or let the LLM rewrite itself.
  * **Dashboard** – plot `reward_log.csv` in Grafana to watch evolution live.

This evolutionary approach transforms prompt engineering from a manual chore into an automated, data-driven optimisation problem. Happy tinkering\! 🐣