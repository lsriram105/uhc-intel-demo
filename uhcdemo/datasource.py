"""Data access layer.

The app never reads files directly: it asks a DataSource for a named table.
Swap the backend with the DATA_BACKEND environment variable, so the same
code runs on the bundled synthetic CSVs locally and on real tables in Azure.

    DATA_BACKEND=local       (default) CSVs in data/synthetic
    DATA_BACKEND=azure_blob  CSV/Parquet files in an Azure Blob Storage container
    DATA_BACKEND=sql         Tables in Azure SQL / Synapse / Databricks SQL via SQLAlchemy

Table names the app expects: lgus, facilities, tb_screening, tb_notifications,
dengue_weekly, members. Keep the same columns (see data/synthetic/*.csv) when
mapping real IQVIA, DOH or PhilHealth extracts onto them.
"""
from __future__ import annotations

import io
import json
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ["lgus", "facilities", "tb_screening", "tb_notifications", "dengue_weekly", "members"]
DATE_COLS = {"facilities": ["license_expiry", "last_updated"], "dengue_weekly": ["week_start"],
             "tb_screening": ["screen_date"], "members": ["dob"]}


class DataSource:
    name = "base"

    def load(self, table: str) -> pd.DataFrame:  # pragma: no cover - interface
        raise NotImplementedError

    def _parse(self, table: str, df: pd.DataFrame) -> pd.DataFrame:
        for c in DATE_COLS.get(table, []):
            if c in df:
                df[c] = pd.to_datetime(df[c], errors="coerce")
        if "psgc" in df:
            df["psgc"] = df["psgc"].astype(str)
        if "lgu_psgc" in df:
            df["lgu_psgc"] = df["lgu_psgc"].astype(str)
        return df


class LocalCSVSource(DataSource):
    name = "Local synthetic CSV"

    def __init__(self, folder: Path | str = ROOT / "data" / "synthetic"):
        self.folder = Path(folder)

    def load(self, table: str) -> pd.DataFrame:
        return self._parse(table, pd.read_csv(self.folder / f"{table}.csv"))


class AzureBlobSource(DataSource):
    """Reads <prefix>/<table>.parquet or .csv from a Blob container.

    Auth: AZURE_STORAGE_CONNECTION_STRING, or managed identity / az login via
    DefaultAzureCredential with AZURE_STORAGE_ACCOUNT_URL.
    """
    name = "Azure Blob Storage"

    def __init__(self):
        from azure.storage.blob import BlobServiceClient  # optional dependency
        conn = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
        if conn:
            svc = BlobServiceClient.from_connection_string(conn)
        else:
            from azure.identity import DefaultAzureCredential
            svc = BlobServiceClient(os.environ["AZURE_STORAGE_ACCOUNT_URL"], credential=DefaultAzureCredential())
        self.container = svc.get_container_client(os.getenv("AZURE_STORAGE_CONTAINER", "uhc-demo"))
        self.prefix = os.getenv("AZURE_STORAGE_PREFIX", "synthetic").strip("/")

    def load(self, table: str) -> pd.DataFrame:
        for ext, reader in ((".parquet", pd.read_parquet), (".csv", pd.read_csv)):
            blob = self.container.get_blob_client(f"{self.prefix}/{table}{ext}")
            if blob.exists():
                return self._parse(table, reader(io.BytesIO(blob.download_blob().readall())))
        raise FileNotFoundError(f"{self.prefix}/{table}.parquet|csv not found in container")


class SQLSource(DataSource):
    """Reads tables via SQLAlchemy, e.g. Azure SQL:
    SQL_CONNECTION_URL="mssql+pyodbc://user:pwd@server.database.windows.net/db?driver=ODBC+Driver+18+for+SQL+Server"
    """
    name = "SQL database"

    def __init__(self):
        import sqlalchemy as sa  # optional dependency
        self.engine = sa.create_engine(os.environ["SQL_CONNECTION_URL"])
        self.schema = os.getenv("SQL_SCHEMA", "uhc_demo")

    def load(self, table: str) -> pd.DataFrame:
        return self._parse(table, pd.read_sql_table(table, self.engine, schema=self.schema))


@lru_cache(maxsize=1)
def get_source() -> DataSource:
    backend = os.getenv("DATA_BACKEND", "local").lower()
    return {"azure_blob": AzureBlobSource, "sql": SQLSource}.get(backend, LocalCSVSource)()


@lru_cache(maxsize=None)
def table(name: str) -> pd.DataFrame:
    return get_source().load(name)


@lru_cache(maxsize=1)
def geojson() -> dict:
    return json.loads((ROOT / "data" / "geo" / "zamboanga_peninsula.geojson").read_text())


@lru_cache(maxsize=1)
def manifest() -> dict:
    p = ROOT / "data" / "synthetic" / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {"as_of_week_start": "unknown", "synthetic": True}
