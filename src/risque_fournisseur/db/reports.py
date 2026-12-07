"""Read-only queries behind the illustrative cells of the notebook (plans/005).

One function per cell; each takes an engine and returns a small table. The SQL is static text, and
every reading of the bronze keeps only the latest succeeded batch, as the silver build does.
"""

import pandas as pd
from sqlalchemy import Engine, text

from risque_fournisseur.quality import PENALTIES, RULES_VERSION, status

LATEST_BATCHES = """
    SELECT DISTINCT ON (target_table) batch_id, target_table, source_file, source_sha256,
           rows_read, rows_written, status, finished_at
    FROM ops.ingestion_batch
    WHERE status = 'succeeded'
    ORDER BY target_table, finished_at DESC
"""


def _read(engine: Engine, sql: str) -> pd.DataFrame:
    with engine.connect() as connection:
        return pd.read_sql(text(sql), connection)


def ingestion_batches(engine: Engine) -> pd.DataFrame:
    """I1: the latest succeeded batch of each bronze table."""
    frame = _read(engine, LATEST_BATCHES)
    frame["source_sha256"] = frame["source_sha256"].str[:16] + "…"
    frame["finished_at"] = frame["finished_at"].dt.strftime("%Y-%m-%d %H:%M")
    return frame.drop(columns="batch_id").reset_index(drop=True)


def derivation_last_pass(engine: Engine) -> pd.DataFrame:
    """I2: the latest succeeded pass of each derived column."""
    return _read(
        engine,
        """
        SELECT DISTINCT ON (target_table, target_column) target_table, target_column,
               rule_version, rows_scanned, rows_filled, rows_null
        FROM ops.derivation_run
        WHERE status = 'succeeded'
        ORDER BY target_table, target_column, finished_at DESC
        """,
    )


def confidence_distribution(engine: Engine) -> pd.DataFrame:
    """I3: rows per confidence status, latest batch of each supplier bronze table."""
    scores = _read(
        engine,
        """
        WITH latest AS (
            SELECT DISTINCT ON (target_table) batch_id
            FROM ops.ingestion_batch
            WHERE status = 'succeeded'
            ORDER BY target_table, finished_at DESC
        )
        SELECT 'bronze.bronze_supplier' AS bronze_table, confidence_score
        FROM bronze.bronze_supplier JOIN latest USING (batch_id)
        UNION ALL
        SELECT 'bronze.bronze_supplier_sample', confidence_score
        FROM bronze.bronze_supplier_sample JOIN latest USING (batch_id)
        """,
    )
    scores["status"] = scores["confidence_score"].map(status)
    # no total row: the full file and the sample must not be added together
    table = pd.crosstab(scores["bronze_table"], scores["status"])
    table = table.reindex(columns=["valid", "warning", "invalid"], fill_value=0)
    table.columns.name = None
    return table.assign(total=table.sum(axis=1))


def confidence_reasons(engine: Engine) -> pd.DataFrame:
    """I3: occurrences of each reason in the full supplier file (latest batch), with its penalty."""
    comments = _read(
        engine,
        """
        SELECT confidence_comment
        FROM bronze.bronze_supplier
        WHERE batch_id = (
            SELECT batch_id FROM ops.ingestion_batch
            WHERE status = 'succeeded' AND target_table = 'bronze.bronze_supplier'
            ORDER BY finished_at DESC LIMIT 1
        )
        """,
    )["confidence_comment"]
    reasons = comments.dropna().str.split("; ").explode().str.split(":").str[0]
    counts = reasons.value_counts().reindex(list(PENALTIES), fill_value=0)
    return pd.DataFrame(
        {"penalty": [-p for p in PENALTIES.values()], "occurrences": counts.to_numpy()},
        index=pd.Index(list(PENALTIES), name=f"reason ({RULES_VERSION})"),
    )


def silver_counts(engine: Engine) -> pd.DataFrame:
    """I4: rows of each silver table, and the conservation bronze = silver + quarantine."""
    return _read(
        engine,
        """
        WITH latest AS (
            SELECT batch_id FROM ops.ingestion_batch
            WHERE status = 'succeeded' AND target_table = 'bronze.bronze_supplier'
            ORDER BY finished_at DESC LIMIT 1
        )
        SELECT 'silver.silver_purchase_category' AS counted,
               (SELECT count(*) FROM silver.silver_purchase_category) AS row_count
        UNION ALL SELECT 'silver.silver_supplier', (SELECT count(*) FROM silver.silver_supplier)
        UNION ALL SELECT 'silver.silver_supplier_outcome',
               (SELECT count(*) FROM silver.silver_supplier_outcome)
        UNION ALL SELECT 'silver.silver_quarantine', (SELECT count(*) FROM silver.silver_quarantine)
        UNION ALL SELECT 'bronze.bronze_supplier (latest batch)',
               (SELECT count(*) FROM bronze.bronze_supplier JOIN latest USING (batch_id))
        UNION ALL SELECT 'silver_supplier + silver_quarantine',
               (SELECT count(*) FROM silver.silver_supplier)
               + (SELECT count(*) FROM silver.silver_quarantine)
        """,
    )


def quarantine_by_reason(engine: Engine) -> pd.DataFrame:
    """I4: the quarantine by reason, disposition and rule."""
    return _read(
        engine,
        """
        SELECT reason_code, disposition, rule_name, rule_version, count(*) AS row_count
        FROM silver.silver_quarantine
        GROUP BY reason_code, disposition, rule_name, rule_version
        ORDER BY row_count DESC
        """,
    )


def gold_gate(engine: Engine) -> pd.DataFrame:
    """I5: every check of the latest gold validation gate."""
    frame = _read(
        engine,
        """
        SELECT check_name, expected, observed, status, checked_at
        FROM gold.gold_data_quality
        WHERE run_id = (
            SELECT run_id FROM gold.gold_data_quality
            ORDER BY checked_at DESC, check_id DESC LIMIT 1
        )
        ORDER BY check_id
        """,
    )
    frame["checked_at"] = frame["checked_at"].dt.strftime("%Y-%m-%d %H:%M")
    return frame


def gold_counts(engine: Engine) -> pd.DataFrame:
    """I5: rows of the gold tables, with the targets and the split as stored."""
    return _read(
        engine,
        """
        SELECT (SELECT count(*) FROM gold.gold_supplier_features) AS features_rows,
               count(*) AS outcomes_rows,
               count(*) FILTER (WHERE risque_defaut) AS at_risk,
               count(*) FILTER (WHERE split IS NOT NULL) AS split_filled
        FROM gold.gold_supplier_outcomes
        """,
    )
