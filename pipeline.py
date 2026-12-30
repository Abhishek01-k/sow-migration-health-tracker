from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"

JIRA_CSV = DATA_DIR / "sample_jira.csv"
SOW_XLSX = DATA_DIR / "sample_sow.xlsx"
REPORT_XLSX = OUTPUT_DIR / "health_report.xlsx"
LOG_FILE = OUTPUT_DIR / "pipeline.log"


def setup_logging() -> logging.Logger:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("sow_migration_health_tracker")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def sha256_record(row: pd.Series, columns: list[str]) -> str:
    payload = {col: "" if pd.isna(row[col]) else str(row[col]).strip() for col in columns}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_inputs(logger: logging.Logger) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not JIRA_CSV.exists():
        raise FileNotFoundError(f"Missing input file: {JIRA_CSV}")
    if not SOW_XLSX.exists():
        raise FileNotFoundError(f"Missing input file: {SOW_XLSX}")

    jira_df = pd.read_csv(JIRA_CSV)
    sow_df = pd.read_excel(SOW_XLSX)

    jira_df.columns = [c.strip().lower().replace(" ", "_") for c in jira_df.columns]
    sow_df.columns = [c.strip().lower().replace(" ", "_") for c in sow_df.columns]

    logger.info("Loaded %d Jira rows and %d SOW rows.", len(jira_df), len(sow_df))
    return jira_df, sow_df


def process_jira(jira_df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    df = jira_df.copy()

    for col in ("ticket_id", "workstream", "status", "owner", "due_date"):
        if col not in df.columns:
            df[col] = ""

    df["due_date_parsed"] = pd.to_datetime(df["due_date"], errors="coerce")
    today = pd.Timestamp.now().normalize()
    df["is_overdue"] = df["due_date_parsed"].notna() & (df["due_date_parsed"] < today) & (
        df["status"].astype(str).str.lower() != "done"
    )

    hash_cols = [c for c in df.columns if c not in ("record_hash", "due_date_parsed")]
    df["record_hash"] = df.apply(lambda r: sha256_record(r, hash_cols), axis=1)

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["record_hash"], keep="first").reset_index(drop=True)
    logger.info("Jira deduplicated: %d -> %d rows.", before_dedup, len(df))

    def rag_status(row: pd.Series) -> str:
        status = str(row["status"]).strip().lower()
        if status == "done":
            return "Green"
        if bool(row["is_overdue"]) or status in ("blocked", "escalated"):
            return "Red"
        return "Amber"

    df["rag_status"] = df.apply(rag_status, axis=1)
    df["due_date"] = df["due_date_parsed"].dt.strftime("%Y-%m-%d").fillna("")
    return df.drop(columns=["due_date_parsed"])


def process_sow(sow_df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    df = sow_df.copy()

    for col in ("sow_id", "workstream", "planned_budget", "actual_spend"):
        if col not in df.columns:
            df[col] = 0.0

    df["planned_budget"] = pd.to_numeric(df["planned_budget"], errors="coerce").fillna(0.0)
    df["actual_spend"] = pd.to_numeric(df["actual_spend"], errors="coerce").fillna(0.0)
    df["variance"] = df["actual_spend"] - df["planned_budget"]
    df["variance_pct"] = df.apply(
        lambda r: round((r["variance"] / r["planned_budget"]) * 100, 2) if r["planned_budget"] else 0.0,
        axis=1,
    )

    hash_cols = [c for c in df.columns if c != "record_hash"]
    df["record_hash"] = df.apply(lambda r: sha256_record(r, hash_cols), axis=1)

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["record_hash"], keep="first").reset_index(drop=True)
    logger.info("SOW deduplicated: %d -> %d rows.", before_dedup, len(df))
    return df


def build_summary(jira_df: pd.DataFrame, sow_df: pd.DataFrame) -> pd.DataFrame:
    rag_counts = jira_df["rag_status"].value_counts().to_dict()
    rows = [
        {"metric": "run_timestamp_utc", "value": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")},
        {"metric": "jira_total_rows", "value": int(len(jira_df))},
        {"metric": "jira_red_count", "value": int(rag_counts.get("Red", 0))},
        {"metric": "jira_amber_count", "value": int(rag_counts.get("Amber", 0))},
        {"metric": "jira_green_count", "value": int(rag_counts.get("Green", 0))},
        {"metric": "jira_overdue_count", "value": int(jira_df["is_overdue"].sum())},
        {"metric": "sow_total_rows", "value": int(len(sow_df))},
        {"metric": "sow_planned_budget", "value": round(float(sow_df["planned_budget"].sum()), 2)},
        {"metric": "sow_actual_spend", "value": round(float(sow_df["actual_spend"].sum()), 2)},
        {"metric": "sow_total_variance", "value": round(float(sow_df["variance"].sum()), 2)},
    ]
    return pd.DataFrame(rows)


def write_report(summary_df: pd.DataFrame, jira_df: pd.DataFrame, sow_df: pd.DataFrame, logger: logging.Logger) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    exceptions_df = jira_df[jira_df["rag_status"].isin(["Red", "Amber"])].copy()

    with pd.ExcelWriter(REPORT_XLSX, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Executive_Summary", index=False)
        exceptions_df.to_excel(writer, sheet_name="RAG_Exceptions", index=False)
        jira_df.to_excel(writer, sheet_name="Jira_Processed", index=False)
        sow_df.to_excel(writer, sheet_name="SOW_Variance", index=False)

    logger.info("Wrote report to %s", REPORT_XLSX)


def main() -> None:
    logger = setup_logging()
    jira_raw, sow_raw = load_inputs(logger)
    jira_processed = process_jira(jira_raw, logger)
    sow_processed = process_sow(sow_raw, logger)
    summary_df = build_summary(jira_processed, sow_processed)
    write_report(summary_df, jira_processed, sow_processed, logger)


if __name__ == "__main__":
    main()
