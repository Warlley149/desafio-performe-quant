"""Ingest the X and Y time series into the local SQLite database."""

import sqlite3
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "Dados-XY-Legendas"
DATABASE_DIR = ROOT_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "performe_quant.db"
DATE_FORMAT = "%Y.%m.%d %H:%M:%S"

CSV_TABLES = {
    "X_WIN$N_Period_5_Padrao_1.csv": "serie_x",
    "Y_WIN$N_Period_5_Padrao_1.csv": "serie_y",
}


def main() -> None:
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DATABASE_PATH) as connection:
        for csv_name, table_name in CSV_TABLES.items():
            csv_path = DATA_DIR / csv_name
            data = pd.read_csv(csv_path, sep=";")
            data["Data"] = pd.to_datetime(data["Data"], format=DATE_FORMAT)
            data.to_sql(table_name, connection, if_exists="replace", index=False)
            connection.execute(
                f"CREATE INDEX idx_{table_name}_ciclo_data "
                f"ON {table_name} (CICLO, Data)"
            )

        for table_name in CSV_TABLES.values():
            result = connection.execute(
                f"""
                SELECT
                    COUNT(*) AS total_linhas,
                    COUNT(DISTINCT CICLO) AS ciclos_unicos,
                    (SELECT Data FROM {table_name} ORDER BY Data ASC LIMIT 1)
                        AS primeira_data,
                    (SELECT Data FROM {table_name} ORDER BY Data DESC LIMIT 1)
                        AS ultima_data
                FROM {table_name}
                """
            ).fetchone()
            print(
                f"{table_name}: total de linhas={result[0]}, "
                f"ciclos únicos={result[1]}, primeira data={result[2]}, "
                f"última data={result[3]}"
            )


if __name__ == "__main__":
    main()