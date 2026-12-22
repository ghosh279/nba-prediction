# run every sql file on the parquet data with duckdb
from pathlib import Path

import duckdb


def connect(data_dir="data"):
    base = Path(data_dir) / "processed"
    tables = {
        "events": base / "modeling_table.parquet",
        "games": base / "games" / "*" / "games.parquet",
        "predictions": base / "test_predictions.parquet",
    }

    con = duckdb.connect()
    con.execute("CREATE SCHEMA winprob")
    for name, path in tables.items():
        con.execute(
            f"CREATE VIEW winprob.{name} AS SELECT * FROM "
            f"read_parquet('{path.as_posix()}', hive_partitioning = false)"
        )
    return con


def run_file(con, path):
    # one file can have more than one query
    results = []
    for statement in con.extract_statements(Path(path).read_text(encoding="utf-8")):
        results.append(con.execute(statement).df())
    return results


def main():
    con = connect()
    for path in sorted(Path("sql").glob("*.sql")):
        print(f"\n{path.name}")
        for result in run_file(con, path):
            print(f"{len(result)} rows")
            print(result.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
