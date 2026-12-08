"""Compare static, online, and ADWIN-triggered LSTM strategies."""

import importlib.util
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf
from river.drift import ADWIN


ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs"
DATA_PATH = OUTPUT_DIR / "dados_preparados.npz"
INITIAL_WEIGHTS_PATH = OUTPUT_DIR / "weights" / "pesos_iniciais.weights.h5"
METRICS_PATH = OUTPUT_DIR / "resultados_metricas.csv"
HISTORY_PATH = OUTPUT_DIR / "historico_simulacao.npz"

SEED = 42
VAL_END = 600
WINDOW_SIZE = 30

TRAINING_SCRIPT = ROOT_DIR / "src" / "03_treino_base.py"
training_spec = importlib.util.spec_from_file_location(
    "performe_treino_base", TRAINING_SCRIPT
)
if training_spec is None or training_spec.loader is None:
    raise ImportError(f"Não foi possível carregar {TRAINING_SCRIPT}.")
training_module = importlib.util.module_from_spec(training_spec)
sys.modules[training_spec.name] = training_module
training_spec.loader.exec_module(training_module)
criar_lstm = training_module.criar_lstm


def clonar_modelo_inicial(lr: float = 0.0005) -> Any:
    """Create the baseline architecture and load the initial trained weights."""
    model = criar_lstm(input_shape=(38, 10), output_steps=5, lr=lr)
    model.load_weights(INITIAL_WEIGHTS_PATH)
    return model


def _validate_test_data(
    X_all: np.ndarray,
    Y_all: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
) -> None:
    if X_all.ndim != 3 or Y_all.ndim != 2 or X_all.shape[0] != Y_all.shape[0]:
        raise ValueError("X_all e Y_all devem conter os mesmos ciclos.")
    if X_test.ndim != 3 or Y_test.ndim != 2 or len(X_test) != len(Y_test):
        raise ValueError("X_test e Y_test devem conter as mesmas amostras.")
    if X_all.shape[1:] != (38, 10) or Y_all.shape[1] != 5:
        raise ValueError("Tensores preparados devem ter shapes (ciclos, 38, 10) e (ciclos, 5).")
    if X_test.shape[1:] != X_all.shape[1:] or Y_test.shape[1:] != Y_all.shape[1:]:
        raise ValueError("Os shapes por amostra do teste devem corresponder aos dados gerais.")
    if VAL_END + len(X_test) != len(X_all):
        raise ValueError("X_test deve corresponder aos ciclos globais após val_end=600.")
    if not np.array_equal(X_test, X_all[VAL_END:]) or not np.array_equal(
        Y_test, Y_all[VAL_END:]
    ):
        raise ValueError("X_test/Y_test não correspondem aos ciclos globais 601 em diante.")


def _metrics(y_true: np.ndarray, predictions: np.ndarray) -> tuple[float, float, float]:
    errors = predictions - y_true
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    directional_accuracy = float(
        np.mean(np.sign(predictions[:, -1]) == np.sign(y_true[:, -1])) * 100.0
    )
    return mae, rmse, directional_accuracy


def _online_window(
    X_all: np.ndarray, Y_all: np.ndarray, idx_global: int
) -> tuple[np.ndarray, np.ndarray]:
    start = max(0, idx_global - WINDOW_SIZE + 1)
    return X_all[start : idx_global + 1], Y_all[start : idx_global + 1]


def main() -> None:
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    with np.load(DATA_PATH) as prepared_data:
        X_all = prepared_data["X_all"]
        Y_all = prepared_data["Y_all"]
        X_test = prepared_data["X_test"]
        Y_test = prepared_data["Y_test"]

    _validate_test_data(X_all, Y_all, X_test, Y_test)

    test_count = len(X_test)
    predictions: dict[str, np.ndarray] = {
        "baseline": np.zeros_like(Y_test),
    }
    errors_by_cycle: dict[str, np.ndarray] = {
        "baseline": np.mean(np.abs(predictions["baseline"] - Y_test), axis=1)
    }
    timings: dict[str, float] = {
        "baseline": 0.0,
    }
    updates: dict[str, int] = {
        "baseline": 0,
    }

    static_model = clonar_modelo_inicial()
    start_time = time.time()
    predictions["static"] = static_model.predict(X_test, verbose=0)
    timings["static"] = time.time() - start_time
    errors_by_cycle["static"] = np.mean(
        np.abs(predictions["static"] - Y_test), axis=1
    )
    updates["static"] = 0

    continuous_model = clonar_modelo_inicial()
    predictions["continuous"] = np.empty_like(Y_test)
    start_time = time.time()
    for i in range(test_count):
        predictions["continuous"][i] = continuous_model.predict(
            X_test[i : i + 1], verbose=0
        )[0]
        idx_global = VAL_END + i
        window_x, window_y = _online_window(X_all, Y_all, idx_global)
        continuous_model.fit(
            window_x,
            window_y,
            epochs=3,
            batch_size=16,
            verbose=0,
        )
    timings["continuous"] = time.time() - start_time
    errors_by_cycle["continuous"] = np.mean(
        np.abs(predictions["continuous"] - Y_test), axis=1
    )
    updates["continuous"] = test_count

    adwin_model = clonar_modelo_inicial()
    detector = ADWIN(delta=0.01)
    predictions["adwin"] = np.empty_like(Y_test)
    drift_points: list[int] = []
    start_time = time.time()
    for i in range(test_count):
        prediction = adwin_model.predict(X_test[i : i + 1], verbose=0)[0]
        predictions["adwin"][i] = prediction
        cycle_mae = float(np.mean(np.abs(prediction - Y_test[i])))
        detector.update(cycle_mae)

        if detector.drift_detected:
            drift_points.append(i)
            idx_global = VAL_END + i
            window_x, window_y = _online_window(X_all, Y_all, idx_global)
            adwin_model.fit(
                window_x,
                window_y,
                epochs=5,
                batch_size=16,
                verbose=0,
            )
    timings["adwin"] = time.time() - start_time
    errors_by_cycle["adwin"] = np.mean(
        np.abs(predictions["adwin"] - Y_test), axis=1
    )
    updates["adwin"] = len(drift_points)

    strategy_names = {
        "baseline": "Baseline (Retorno 0)",
        "static": "LSTM Estática",
        "continuous": "LSTM Online Contínua",
        "adwin": "LSTM + ADWIN",
    }
    rows = []
    for key, strategy_name in strategy_names.items():
        mae, rmse, directional_accuracy = _metrics(Y_test, predictions[key])
        rows.append(
            {
                "Estratégia": strategy_name,
                "MAE (%)": mae,
                "RMSE (%)": rmse,
                "Acerto Direcional (%)": directional_accuracy,
                "Atualizações": updates[key],
                "Tempo Online (s)": timings[key],
            }
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_frame = pd.DataFrame(rows)
    metrics_frame.to_csv(METRICS_PATH, index=False)
    simulation_arrays = {
        f"pred_{key}": values.astype(np.float32, copy=False)
        for key, values in predictions.items()
    }
    simulation_arrays.update(
        {
            f"errors_{key}_by_cycle": values.astype(np.float32, copy=False)
            for key, values in errors_by_cycle.items()
        }
    )
    simulation_arrays["drift_points"] = np.asarray(drift_points, dtype=np.int32)
    np.savez_compressed(HISTORY_PATH, **simulation_arrays)

    print(metrics_frame.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"Índices de mudanças detectadas pelo ADWIN: {drift_points}")
    print(f"Métricas salvas em: {METRICS_PATH}")
    print(f"Histórico salvo em: {HISTORY_PATH}")


if __name__ == "__main__":
    main()