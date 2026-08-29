# Contributing to Causal Decision Agent

Thank you for your interest in contributing to **Causal Decision Agent**! We welcome contributions of all kinds: bug fixes, documentation improvements, new statistical methods, and feature proposals.

---

## 🏛️ Core Principles to Keep in Mind

1. **LLM Never Computes Statistics**: All numerical computations and statistical estimations must be implemented in `stat_runtime/`.
2. **Tools Return Measurements, Not Verdicts**: Statistical tools output structured JSON results with point estimates, standard errors, confidence intervals, and p-values. The `DecisionEngine` interprets them.
3. **Guardrail Invariants**: Guardrail metrics take precedence over primary metric gains. Any new decision logic must preserve this invariant.
4. **Reproducibility**: Every statistical run must produce a verifiable provenance record (`ProvenanceArtifact`).

---

## 🛠️ Development Setup

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/causal-decision-agent.git
cd causal-decision-agent
```

### 2. Create and activate a virtual environment
```bash
# On Linux/macOS
python -m venv .venv
source .venv/bin/activate

# On Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
pip install -e .
```

---

## 🧪 Testing & Code Quality

Before submitting a pull request, ensure all tests and lint checks pass:

### Run the test suite
```bash
pytest
```

### Run the benchmark harness
```bash
pytest tests/eval/test_eval_scenarios.py -s
```

### Formatting & Linting
We use [Ruff](https://github.com/astral-sh/ruff) and [Black](https://github.com/psf/black) for linting and code formatting:
```bash
ruff check src tests
black --check src tests
```

---

## 📬 Pull Request Workflow

1. **Fork** the repository and create a new branch from `main`:
   ```bash
   git checkout -b feature/your-feature-name
   ```
2. **Write clean, documented code** with accompanying unit tests under `tests/unit/` or benchmark scenarios under `tests/eval/`.
3. **Ensure all tests pass** (`pytest`).
4. **Commit your changes** following conventional commit guidelines:
   ```bash
   git commit -m "feat(stat_runtime): add support for synthetic control method"
   ```
5. **Push your branch** to your fork and open a Pull Request against `main`.
6. Provide a clear description in your PR explaining the rationale, changes made, and test verification results.

---

## 📜 Code of Conduct

Please note that this project is released with a [Contributor Code of Conduct](CODE_OF_CONDUCT.md). By participating in this project you agree to abide by its terms.
