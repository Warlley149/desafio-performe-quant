"""Train the baseline LSTM model on the prepared cycle tensors."""

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, LSTM, Masking
from tensorflow.keras.optimizers import Adam


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "outputs" / "dados_preparados.npz"
OUTPUT_DIR = ROOT_DIR / "outputs"
WEIGHTS_DIR = OUTPUT_DIR / "weights"
WEIGHTS_PATH = WEIGHTS_DIR / "pesos_iniciais.weights.h5"
HISTORY_PATH = OUTPUT_DIR / "historico_treino_base.csv"

SEED = 42
EPOCHS = 50
BATCH_SIZE = 32


def criar_lstm(input_shape: tuple[int, int], output_steps: int = 5, lr: float = 0.001):
    """Build and compile the baseline sequence-to-vector LSTM."""
    model = Sequential(
        [
            tf.keras.Input(shape=input_shape),
            Masking(mask_value=-999.0),
            LSTM(64, return_sequences=False),
            Dropout(0.2),
            Dense(32, activation="relu"),
            Dense(output_steps),
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="mse",
        metrics=["mae"],
    )
    return model


def main() -> None:
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    with np.load(DATA_PATH) as prepared_data:
        X_train = prepared_data["X_train"]
        Y_train = prepared_data["Y_train"]
        X_val = prepared_data["X_val"]
        Y_val = prepared_data["Y_val"]

    if X_train.ndim != 3 or X_val.ndim != 3:
        raise ValueError("X_train e X_val devem ter shape (amostras, timesteps, features).")
    if Y_train.ndim != 2 or Y_val.ndim != 2 or Y_train.shape[1] != 5:
        raise ValueError("Y_train e Y_val devem ter cinco alvos por ciclo.")
    if X_train.shape[1:] != X_val.shape[1:]:
        raise ValueError("X_train e X_val devem ter o mesmo shape por amostra.")
    if len(X_train) != len(Y_train) or len(X_val) != len(Y_val):
        raise ValueError("Cada amostra de entrada deve ter um alvo correspondente.")

    model = criar_lstm(input_shape=X_train.shape[1:], output_steps=Y_train.shape[1])
    model.summary()

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
    )
    history = model.fit(
        X_train,
        Y_train,
        validation_data=(X_val, Y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stopping],
        verbose=1,
    )

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save_weights(WEIGHTS_PATH)
    history_frame = pd.DataFrame(history.history)
    history_frame.to_csv(HISTORY_PATH, index=False)

    epochs_executed = len(history_frame)
    final_metrics = history_frame.iloc[-1]
    print(f"Épocas executadas: {epochs_executed}")
    print(
        f"Treino — loss={final_metrics['loss']:.6f}, "
        f"mae={final_metrics['mae']:.6f}"
    )
    print(
        f"Validação — loss={final_metrics['val_loss']:.6f}, "
        f"mae={final_metrics['val_mae']:.6f}"
    )
    print(f"Pesos salvos em: {WEIGHTS_PATH}")
    print(f"Histórico salvo em: {HISTORY_PATH}")


if __name__ == "__main__":
    main()