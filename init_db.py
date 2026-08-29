"""Database initialization script.

Generates all 16 canonical benchmark scenarios and saves them into a local
persistent DuckDB database file ('causal_decision_agent.db').
"""

import os
from causal_agent.data.duckdb_source import DuckDBSource
from causal_agent.eval.synthetic_data import generate_benchmark_scenarios

DB_FILE = "causal_decision_agent.db"


def main():
    # Remove existing database file if present to start fresh
    if os.path.exists(DB_FILE):
        os.remove(DB_FILE)
        print(f"Removed existing database file '{DB_FILE}'")

    print(f"Initializing persistent database '{DB_FILE}'...")
    db = DuckDBSource(DB_FILE)
    
    scenarios = generate_benchmark_scenarios(db, random_seed=42)
    print(f"Successfully generated and loaded {len(scenarios)} scenarios into '{DB_FILE}'.")
    
    db.close()
    print("Database initialization complete.")


if __name__ == "__main__":
    main()
