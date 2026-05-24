"""V-CODE-001 bootstrap smoke test.

Confirms the editable install resolves the Vigil package tree and the FAERS
baseline parquet bundled at vigil/data/faers_seed.parquet is readable.
"""

from pathlib import Path

import polars as pl


def test_vigil_packages_importable() -> None:
    import shared  # noqa: F401
    import vigil.vigil_core  # noqa: F401
    import vigil.vigil_mcp  # noqa: F401
    import vigil.vigil_orchestrator  # noqa: F401


def test_faers_seed_parquet_loads() -> None:
    parquet = Path(__file__).resolve().parent.parent / "data" / "faers_seed.parquet"
    df = pl.read_parquet(parquet)
    assert df.height > 0
    assert {"drug", "event", "report_count", "source"}.issubset(set(df.columns))
