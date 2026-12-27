"""Pytest fixtures and configuration for Causal Decision Agent."""

import numpy as np
import pandas as pd
import pytest

from causal_agent.data.duckdb_source import DuckDBSource
from causal_agent.eval.synthetic_data import generate_benchmark_scenarios


@pytest.fixture
def memory_db():
    """In-memory DuckDB database fixture."""
    db = DuckDBSource(":memory:")
    yield db
    db.close()


@pytest.fixture
def populated_db():
    """DuckDB populated with all canonical benchmark scenarios."""
    db = DuckDBSource(":memory:")
    scenarios = generate_benchmark_scenarios(db, random_seed=42)
    yield db, scenarios
    db.close()


@pytest.fixture
def sample_ab_data():
    """Sample A/B test data fixture with known +5% lift."""
    rng = np.random.default_rng(42)
    n = 2000
    w = rng.binomial(1, 0.5, size=n)
    # Control conversion 10%, treatment 15%
    y = np.where(w == 1, rng.binomial(1, 0.15, size=n), rng.binomial(1, 0.10, size=n))
    return pd.DataFrame(
        {
            "user_id": [f"u_{i}" for i in range(n)],
            "variant": np.where(w == 1, "treatment", "control"),
            "is_treated": w,
            "conversion": y,
        }
    )
