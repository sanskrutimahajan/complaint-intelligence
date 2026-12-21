import pandas as pd

from complaint_intel.config import DataConfig, PATHS
from complaint_intel.data.prepare import clean, clean_text, load_raw, time_split


def test_clean_text_collapses_redactions():
    assert clean_text("Paid on XX/XX/XXXX to   XXXX bank") == "Paid on [REDACTED] / [REDACTED] / [REDACTED] to [REDACTED] bank"


def test_time_split_has_no_leakage(trained):
    df = clean(load_raw(PATHS.sample_csv), DataConfig(min_class_count=5))
    s = time_split(df, DataConfig(min_class_count=5))
    assert s["train"]["date_received"].max() <= s["val"]["date_received"].min()
    assert s["val"]["date_received"].max() <= s["test"]["date_received"].min()
    assert set(s["test"]["product"]) <= set(s["train"]["product"])


def test_risk_labels_from_tags():
    df = pd.DataFrame({
        "complaint_id": ["1", "2"], "date_received": ["2025-01-01", "2025-01-02"],
        "product": ["Mortgage", "Mortgage"], "tags": ["Older American, Servicemember", None],
        "text": ["x" * 60, "y" * 60],
    })
    out = clean(df, DataConfig(min_class_count=1))
    assert out["risk_older_american"].tolist() == [1, 0]
    assert out["risk_servicemember"].tolist() == [1, 0]


def test_fixed_date_window_is_inclusive():
    df = pd.DataFrame({
        "complaint_id": ["1", "2", "3", "4"],
        "date_received": ["2022-12-31", "2023-01-01", "2025-12-31", "2026-01-01"],
        "product": ["Mortgage"] * 4, "tags": [None] * 4,
        "text": [f"complaint number {i} " * 5 for i in range(4)],
    })
    out = clean(df, DataConfig(min_class_count=1, date_min="2023-01-01", date_max="2025-12-31"))
    assert out["complaint_id"].tolist() == ["2", "3"]


def test_load_raw_reads_mirror_parquet(tmp_path):
    mirror = pd.DataFrame({
        "complaint_id": ["1", "2"], "date_received": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        "product": ["Mortgage", "Mortgage"], "issue": ["a", "b"],
        "consumer_complaint_narrative": ["my mortgage servicer lost my payment " * 3, None],
        "company": ["A", "B"], "state": ["MA", "NY"], "tags": ["Servicemember", None],
    })
    path = tmp_path / "complaints.parquet"
    mirror.to_parquet(path)
    out = load_raw(path)
    assert out["complaint_id"].tolist() == ["1"]  # rows without a narrative are dropped
    assert {"text", "tags", "product", "date_received"} <= set(out.columns)


def test_old_product_names_map_to_current():
    from complaint_intel.data.schema import current_product

    old_reporting = "Credit reporting, credit repair services, or other personal consumer reports"
    assert current_product(old_reporting, "Credit reporting") == "Credit reporting or other personal consumer reports"
    assert current_product(old_reporting, "Credit repair services") == "Debt or credit management"
    assert current_product("Credit card or prepaid card", "Store credit card") == "Credit card"
    assert current_product("Credit card or prepaid card", "Gift card") == "Prepaid card"
    assert current_product("Payday loan, title loan, or personal loan", "Title loan") == (
        "Payday loan, title loan, personal loan, or advance loan")
    assert current_product("Mortgage", "FHA mortgage") == "Mortgage"  # current names pass through
