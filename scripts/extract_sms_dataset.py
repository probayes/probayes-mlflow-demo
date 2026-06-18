"""Extract SMS spam dataset from Databricks Silver table to local CSV.

Usage (run in a Databricks notebook or via databricks-connect):
    %run ./extract_sms_dataset

Or from a local terminal with databricks-connect configured:
    python scripts/extract_sms_dataset.py

The script reads from probayes.slv_sms.spam_training (Silver table)
and saves to data/sms_spam.csv with columns: label, text
"""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def extract_from_databricks():
    """Extract dataset via Databricks SDK (works from any machine with auth)."""
    from shared.mlflow_setup import _load_dotenv, _prepare_databricks_auth

    _load_dotenv()
    _prepare_databricks_auth()

    try:
        from databricks.sdk import WorkspaceClient
        from databricks.sdk.service.sql import StatementState
    except ImportError:
        print("Install databricks-sdk: pip install databricks-sdk")
        sys.exit(1)

    if not os.getenv("DATABRICKS_HOST"):
        print("ERROR: DATABRICKS_HOST non défini.")
        print("Configurer DATABRICKS_HOST et DATABRICKS_TOKEN dans votre environnement ou dans .env.")
        sys.exit(1)

    w = WorkspaceClient()

    # Use SQL warehouse to query the Silver table
    # List available warehouses
    warehouses = list(w.warehouses.list())
    if not warehouses:
        print("ERROR: No SQL warehouse found. Create one in the Databricks workspace.")
        sys.exit(1)

    warehouse_id = warehouses[0].id
    print(f"Using warehouse: {warehouses[0].name} ({warehouse_id})")

    # Query the Silver training table
    statement = w.statement_execution.execute_statement(
        warehouse_id=warehouse_id,
        statement="""
            SELECT label, texte as text
            FROM probayes.slv_sms.spam_training
            ORDER BY event_time
        """,
        wait_timeout="50s",
    )

    if statement.status.state != StatementState.SUCCEEDED:
        print(f"ERROR: Query failed: {statement.status.error}")
        sys.exit(1)

    # Write to CSV — anchor on cwd (local) to avoid Databricks remote path resolution.
    # Le dataset de la démo classique vit dans classic-ml/data/ (monorepo).
    output_path = os.path.join(os.getcwd(), "classic-ml", "data", "sms_spam.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8", newline="") as f:
        f.write("label,text\n")
        for chunk in [statement.result]:
            if chunk and chunk.data_array:
                for row in chunk.data_array:
                    label = row[0] or ""
                    text = (row[1] or "").replace('"', '""')
                    f.write(f'{label},"{text}"\n')

        # Fetch remaining chunks if paginated
        while statement.result.next_chunk_index is not None:
            chunk = w.statement_execution.get_statement_result_chunk_n(statement.id, statement.result.next_chunk_index)
            if chunk and chunk.data_array:
                for row in chunk.data_array:
                    label = row[0] or ""
                    text = (row[1] or "").replace('"', '""')
                    f.write(f'{label},"{text}"\n')
            if not hasattr(chunk, "next_chunk_index") or chunk.next_chunk_index is None:
                break

    # Count rows
    with open(output_path, encoding="utf-8") as f:
        n_rows = sum(1 for _ in f) - 1

    print(f"Extracted {n_rows} rows to {output_path}")


def extract_from_notebook():
    """Alternative: run this cell directly in a Databricks notebook.

    Copy-paste into a notebook cell:

        df = spark.table("probayes.slv_sms.spam_training").select("label", "texte")
        pdf = df.toPandas()
        pdf.columns = ["label", "text"]
        pdf.to_csv("/tmp/sms_spam.csv", index=False)
        print(f"Saved {len(pdf)} rows to /tmp/sms_spam.csv")

    Then download /tmp/sms_spam.csv via:
        - Databricks UI: Workspace > Files
        - Or: databricks fs cp dbfs:/tmp/sms_spam.csv ./data/sms_spam.csv
    """
    pass


if __name__ == "__main__":
    extract_from_databricks()
