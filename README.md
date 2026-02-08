# DocETL Pipeline Optimization

> Automatically optimize LLM-powered data processing pipelines for accuracy and cost using rule-based decomposition (V1) or MCTS-based multi-objective search (MOAR).

## Overview

### What is this?

This workflow takes an existing [DocETL](https://github.com/ucbepic/docetl) pipeline and automatically improves it. Instead of manually tuning prompts, chunking strategies, and model choices, the optimizer explores configurations systematically and finds the best tradeoffs between output quality and LLM API cost.

### Why use this?

Manually optimizing LLM pipelines is tedious and expensive. You have to guess which prompts work better, whether documents should be chunked, which model is cost-effective for each operation, and whether adding validation rounds improves results. This workflow automates that exploration, testing hundreds of configurations and selecting the best ones.

### When to use this?

Use this workflow when:

- Your pipeline produces results that lack depth or accuracy
- Documents exceed LLM context windows and need chunking strategies
- Entity resolution needs automatic threshold tuning
- You want to minimize cost while maintaining quality
- You want to compare multiple optimization strategies systematically

**Example use cases:**

- Optimizing a sentiment analysis pipeline to improve classification accuracy from 70% to 90%
- Reducing the cost of a document summarization pipeline by 60% through model swapping and compression
- Finding the best chunking strategy for processing 100-page legal documents
- Tuning entity deduplication thresholds for a customer data pipeline

---

## Quick Start

### Prerequisites

- Python 3.10+
- An LLM API key (OpenAI, Anthropic, or any [LiteLLM-supported provider](https://docs.litellm.ai/docs/providers))
- A working DocETL pipeline YAML file

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-ucbepic-docetl-pipeline-optimization.git
cd workflow-ucbepic-docetl-pipeline-optimization
pip install -r requirements.txt
```

Set your API key:

```bash
export OPENAI_API_KEY="sk-..."
```

### Basic Usage

**Step 1: Run your baseline pipeline**

```bash
python scripts/run_baseline.py --config config/examples/sentiment_pipeline.yaml
```

**Step 2a: Optimize with V1 (rule-based)**

```bash
python scripts/optimize_v1.py --config config/examples/sentiment_pipeline.yaml
```

**Step 2b: Optimize with MOAR (MCTS-based)**

```bash
python scripts/optimize_moar.py \
    --config config/examples/sentiment_pipeline.yaml \
    --eval-file examples/evaluation_functions/sentiment_eval.py \
    --metric-key accuracy
```

**Step 3: Compare results**

```bash
python scripts/compare_results.py \
    --baseline-output output/baseline.json --baseline-cost 0.15 \
    --optimized-output output/optimized.json --optimized-cost 0.08
```

---

## Project Structure

```
workflow-ucbepic-docetl-pipeline-optimization/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── examples/
│       ├── sentiment_pipeline.yaml    # Example pipeline with optimize flags
│       └── moar_config.yaml           # MOAR optimizer config reference
├── src/
│   ├── __init__.py
│   ├── optimizer/
│   │   ├── __init__.py
│   │   ├── v1_optimizer.py            # V1 rule-based optimization wrapper
│   │   └── moar_optimizer.py          # MOAR MCTS optimization wrapper
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── registry.py                # @register_eval decorator and loader
│   │   └── metrics.py                 # Common metric computation utilities
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── config_loader.py           # YAML loading and validation
│   │   └── runner.py                  # Pipeline execution wrapper
│   └── utils/
│       ├── __init__.py
│       ├── logging_config.py          # Logging setup
│       └── comparison.py              # Baseline vs. optimized comparison
├── scripts/
│   ├── run_baseline.py                # Step 1: Run baseline pipeline
│   ├── optimize_v1.py                 # Step 4a: V1 optimization
│   ├── optimize_moar.py               # Step 4b: MOAR optimization
│   └── compare_results.py             # Step 5: Compare results
└── examples/
    ├── baseline_pipeline/
    │   └── medical_notes.yaml         # Medical entity extraction example
    └── evaluation_functions/
        └── sentiment_eval.py          # Example @register_eval function
```

**Why this structure?** This is an optimization/AutoML workflow with two distinct optimization strategies (V1 and MOAR), an evaluation framework, and pipeline execution. The structure separates these concerns into focused modules:

- `src/optimizer/` contains the two optimization approaches
- `src/evaluation/` handles scoring pipeline outputs
- `src/pipeline/` manages configuration and execution
- `scripts/` provides clear entry points matching the workflow steps
- `examples/` gives working templates to build from

---

## Configuration

### V1 Optimizer

For V1 optimization, mark operations in your pipeline YAML with `optimize: true`:

```yaml
operations:
  - name: extract_entities
    type: map
    optimize: true    # <-- This operation will be optimized
    prompt: |
      ...
```

Then run:

```bash
python scripts/optimize_v1.py --config your_pipeline.yaml
```

### MOAR Optimizer

MOAR requires an evaluation function and additional configuration. You can either:

1. **Pass parameters via CLI** (recommended for getting started):

```bash
python scripts/optimize_moar.py \
    --config pipeline.yaml \
    --eval-file eval.py \
    --metric-key accuracy \
    --max-iterations 20 \
    --models gpt-4o-mini gpt-4o
```

2. **Add optimizer_config to YAML** (for `docetl build` CLI):

```yaml
optimizer_config:
  save_dir: output/moar_results
  available_models: [gpt-4o-mini, gpt-4o]
  evaluation_file: eval.py
  metric_key: accuracy
  max_iterations: 20
  model: gpt-4o
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--config` | Path to pipeline YAML | (required) |
| `--max-threads` | Parallel execution threads | Auto |
| `--eval-file` | Path to `@register_eval` function (MOAR) | (required for MOAR) |
| `--metric-key` | Metric to optimize from eval return dict | (required for MOAR) |
| `--max-iterations` | MCTS iterations for MOAR | `20` |
| `--models` | LLM models the optimizer can try | `gpt-4o-mini gpt-4o` |
| `--exploration-weight` | UCB exploration constant | `1.414` |
| `--rewrite-model` | LLM for the reasoning agent | `gpt-4o` |
| `--preference` | Frontier plan selection: accuracy/cost/balanced | `accuracy` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Author a Baseline Pipeline

Create a YAML pipeline that runs correctly. See `config/examples/sentiment_pipeline.yaml` for a template. Verify it works:

```bash
python scripts/run_baseline.py --config your_pipeline.yaml
```

#### 2. Write an Evaluation Function (MOAR only)

Create a Python file with a function decorated with `@register_eval`:

```python
from docetl.utils_evaluation import register_eval

@register_eval
def my_eval(dataset_file_path: str, results_file_path: str) -> dict:
    # Load and compare results to ground truth
    # Return dict of metric_name -> numeric_score
    return {"accuracy": 0.85, "f1": 0.82}
```

See `examples/evaluation_functions/sentiment_eval.py` for a complete example.

#### 3. Choose an Optimizer

- **V1**: Fast, rule-based. Best for quick improvements (chunking, threshold tuning). No evaluation function needed.
- **MOAR**: Comprehensive, MCTS-based. Explores 25+ rewrite directives. Produces Pareto frontier of accuracy/cost tradeoffs. Requires evaluation function.

#### 4. Run Optimization

V1:
```bash
python scripts/optimize_v1.py --config pipeline.yaml --save-path optimized.yaml
```

MOAR:
```bash
python scripts/optimize_moar.py \
    --config pipeline.yaml \
    --eval-file eval.py \
    --metric-key accuracy \
    --max-iterations 30
```

#### 5. Review and Run Optimized Pipeline

Inspect the generated YAML. The optimizer may have:

- Added split/gather operations for document chunking
- Inserted gleaning rounds for iterative validation
- Swapped models for cost reduction
- Fused or decomposed operations
- Adjusted blocking thresholds for entity resolution

Run the optimized pipeline:

```bash
python scripts/run_baseline.py --config optimized_pipeline.yaml
```

Compare results:

```bash
python scripts/compare_results.py \
    --baseline-output output/baseline.json --baseline-cost 0.15 \
    --optimized-output output/optimized.json --optimized-cost 0.08 \
    --eval-file eval.py --dataset data/input.json
```

### MOAR Directives

The MOAR optimizer can apply 25+ rewrite directives, including:

| Category | Directives |
|----------|-----------|
| **Structural** | Chaining, operator fusion, map-reduce fusion, hierarchical reduce |
| **Quality** | Gleaning, reduce gleaning, clarifying instructions, subtask isolation |
| **Efficiency** | Model cost swapping, cascade filtering, compression, take-head-tail |
| **Chunking** | Document chunking, chunk header summary, top-K chunking |
| **Advanced** | Arbitrary rewrite, map-to-map-resolve-reduce, swap-with-code |

---

## Development

### Running Syntax Checks

```bash
python -m py_compile src/optimizer/v1_optimizer.py
python -m py_compile src/optimizer/moar_optimizer.py
python -m py_compile scripts/run_baseline.py
```

### Using with DocETL CLI Directly

This workflow wraps DocETL's built-in optimization. You can also use DocETL directly:

```bash
# V1 optimization
docetl build pipeline.yaml

# MOAR optimization
docetl build pipeline.yaml --optimizer moar

# Run optimized pipeline
docetl run optimized_pipeline.yaml
```

---

## References

- [DocETL Repository](https://github.com/ucbepic/docetl)
- [MOAR Optimization Guide](https://ucbepic.github.io/docetl/optimization/moar/getting-started)
- [V1 Optimization Overview](https://ucbepic.github.io/docetl/optimization/overview)
- [DocETL Paper (arXiv:2410.12189)](https://arxiv.org/abs/2410.12189)

---

## License

MIT
