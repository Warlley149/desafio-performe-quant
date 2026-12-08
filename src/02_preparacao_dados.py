"""Prepare cycle-based tensors for model training and online evaluation."""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


ROOT_DIR = Path(__file__).resolve().parent.parent
DATABASE_PATH = ROOT_DIR / "database" / "performe_quant.db"
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_PATH = OUTPUT_DIR / "dados_preparados.npz"

MAX_TIMESTEPS = 38
FEATURE_COUNT = 10
TARGET_HORIZON = 5
TRAIN_CYCLE_RANGE = (1, 500)
VAL_CYCLE_RANGE = (501, 600)
TEST_CYCLE_RANGE = (601, 957)


def _cycle_mask(cycles: np.ndarray, cycle_range: tuple[int, int]) -> np.ndarray:
    return (cycles >= cycle_range[0]) & (cycles <= cycle_range[1])


def main() -> None:
    with sqlite3.connect(DATABASE_PATH) as connection:
        x_data = pd.read_sql_query(
            "SELECT * FROM serie_x ORDER BY CICLO ASC, Data ASC",
            connection,
            parse_dates=["Data"],
        )
        y_data = pd.read_sql_query(
            "SELECT * FROM serie_y ORDER BY CICLO ASC, Data ASC",
            connection,
            parse_dates=["Data"],
        )

    feature_columns = [
        column for column in x_data.columns if column not in ("CICLO", "Data")
    ]
    if len(feature_columns) != FEATURE_COUNT:
        raise ValueError(
            f"Esperadas {FEATURE_COUNT} features em serie_x; "
            f"encontradas {len(feature_columns)}."
        )

    cycles = x_data["CICLO"].drop_duplicates().to_numpy(dtype=np.int64)
    expected_cycles = np.arange(
        TRAIN_CYCLE_RANGE[0], TEST_CYCLE_RANGE[1] + 1, dtype=np.int64
    )
    if not np.array_equal(cycles, expected_cycles):
        raise ValueError("serie_x deve conter os ciclos consecutivos de 1 a 957.")
    if not np.array_equal(
        y_data["CICLO"].drop_duplicates().to_numpy(dtype=np.int64), cycles
    ):
        raise ValueError("serie_y e serie_x devem conter os mesmos ciclos.")

    y_counts = y_data.groupby("CICLO", sort=True).size()
    if not (y_counts == TARGET_HORIZON).all():
        raise ValueError(
            f"Cada ciclo de serie_y deve conter {TARGET_HORIZON} registros."
        )

    train_rows = x_data["CICLO"].between(*TRAIN_CYCLE_RANGE)
    scaler = StandardScaler()
    scaler.fit(x_data.loc[train_rows, feature_columns])
    scaled_features = scaler.transform(x_data[feature_columns]).astype(
        np.float32, copy=False
    )

    X_all = np.full(
        (len(cycles), MAX_TIMESTEPS, FEATURE_COUNT),
        -999.0,
        dtype=np.float32,
    )
    last_x_close = (
        x_data.groupby("CICLO", sort=True)
        .tail(1)
        .set_index("CICLO")["X_Close"]
    )
    y_close_by_cycle = {
        int(cycle): values.to_numpy(dtype=np.float64)
        for cycle, values in y_data.groupby("CICLO", sort=True)["Y_Close"]
    }
    Y_all = np.empty((len(cycles), TARGET_HORIZON), dtype=np.float32)

    for cycle_index, (cycle, rows) in enumerate(
        x_data.groupby("CICLO", sort=True)
    ):
        sequence = scaled_features[rows.index.to_numpy()]
        if len(sequence) > MAX_TIMESTEPS:
            raise ValueError(
                f"O ciclo {cycle} excede o limite de {MAX_TIMESTEPS} timesteps."
            )
        X_all[cycle_index, -len(sequence) :, :] = sequence

        reference_close = float(last_x_close.loc[cycle])
        if reference_close == 0:
            raise ValueError(f"X_Close final do ciclo {cycle} não pode ser zero.")
        Y_all[cycle_index] = (
            (y_close_by_cycle[int(cycle)] - reference_close)
            / reference_close
            * 100.0
        )

    train_mask = _cycle_mask(cycles, TRAIN_CYCLE_RANGE)
    val_mask = _cycle_mask(cycles, VAL_CYCLE_RANGE)
    test_mask = _cycle_mask(cycles, TEST_CYCLE_RANGE)
    tensors = {
        "X_all": X_all,
        "Y_all": Y_all,
        "X_train": X_all[train_mask],
        "Y_train": Y_all[train_mask],
        "X_val": X_all[val_mask],
        "Y_val": Y_all[val_mask],
        "X_test": X_all[test_mask],
        "Y_test": Y_all[test_mask],
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUT_PATH, **tensors)

    for name, tensor in tensors.items():
        non_finite_count = int((~np.isfinite(tensor)).sum())
        print(
            f"{name}: shape={tensor.shape}, tipo={tensor.dtype}, "
            f"NaN/Inf={non_finite_count}"
        )

    print(
        "Y_train: média="
        f"{float(np.mean(tensors['Y_train'])):.6f}, "
        f"desvio padrão={float(np.std(tensors['Y_train'])):.6f}"
    )
    print(f"Arquivo salvo em: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()