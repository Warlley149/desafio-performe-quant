"""Generate report figures from the training and drift simulation outputs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
TRAINING_HISTORY_PATH = OUTPUT_DIR / "historico_treino_base.csv"
METRICS_PATH = OUTPUT_DIR / "resultados_metricas.csv"
SIMULATION_HISTORY_PATH = OUTPUT_DIR / "historico_simulacao.npz"

STRATEGIES = {
    "Baseline (Retorno 0)": ("errors_baseline_by_cycle", "#6c757d"),
    "LSTM Estática": ("errors_static_by_cycle", "#2878b5"),
    "LSTM Online Contínua": ("errors_continuous_by_cycle", "#e58b24"),
    "LSTM + ADWIN": ("errors_adwin_by_cycle", "#32936f"),
}
SHORT_LABELS = ["Baseline", "Estática", "Contínua", "ADWIN"]


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    training_history = pd.read_csv(TRAINING_HISTORY_PATH)
    metrics = pd.read_csv(METRICS_PATH)
    with np.load(SIMULATION_HISTORY_PATH) as history:
        simulation_history = {key: history[key] for key in history.files}

    required_history_columns = {"loss", "val_loss"}
    if not required_history_columns.issubset(training_history.columns):
        raise ValueError("O histórico de treino precisa conter loss e val_loss.")
    required_metric_columns = {
        "Estratégia",
        "MAE (%)",
        "Tempo Online (s)",
        "Atualizações",
    }
    if not required_metric_columns.issubset(metrics.columns):
        raise ValueError("A tabela de métricas não contém todas as colunas necessárias.")

    expected_strategies = set(STRATEGIES)
    if set(metrics["Estratégia"]) != expected_strategies:
        raise ValueError("A tabela deve conter as quatro estratégias esperadas.")
    error_lengths = {
        len(simulation_history.get(key, []))
        for key, _ in STRATEGIES.values()
    }
    if len(error_lengths) != 1 or not error_lengths or 0 in error_lengths:
        raise ValueError("Os erros por ciclo das quatro estratégias devem ter o mesmo tamanho.")

    return training_history, metrics, simulation_history


def plot_learning_curve(history: pd.DataFrame) -> Path:
    epochs = np.arange(1, len(history) + 1)
    best_index = int(history["val_loss"].to_numpy().argmin())
    best_epoch = int(epochs[best_index])
    best_val_loss = float(history.loc[best_index, "val_loss"])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["loss"], label="Treino", color="#2878b5", linewidth=2)
    ax.plot(
        epochs,
        history["val_loss"],
        label="Validação",
        color="#e58b24",
        linewidth=2,
    )
    ax.scatter(
        [best_epoch],
        [best_val_loss],
        color="#c43c39",
        edgecolor="white",
        linewidth=0.8,
        s=75,
        zorder=3,
        label=f"Menor val_loss (época {best_epoch})",
    )
    ax.annotate(
        f"Época {best_epoch}",
        (best_epoch, best_val_loss),
        xytext=(10, 12),
        textcoords="offset points",
        color="#9d2f2c",
    )
    ax.set(
        title="Curva de aprendizado — LSTM base",
        xlabel="Época",
        ylabel="Loss (MSE)",
        xlim=(1, len(history)),
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    output_path = FIGURES_DIR / "01_curva_aprendizado_base.png"
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_drift_errors(history: dict[str, np.ndarray]) -> Path:
    cycle_count = len(history["errors_baseline_by_cycle"])
    cycles = np.arange(601, 601 + cycle_count)
    drift_points = np.asarray(history.get("drift_points", []), dtype=int)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for label, (key, color) in STRATEGIES.items():
        rolling_mae = (
            pd.Series(history[key])
            .rolling(window=15, min_periods=1)
            .mean()
            .to_numpy()
        )
        ax.plot(cycles, rolling_mae, label=label, color=color, linewidth=1.8)

    for drift_index in drift_points:
        if 0 <= drift_index < cycle_count:
            ax.axvline(
                cycles[drift_index],
                color="#c43c39",
                alpha=0.7,
                linestyle=":",
                linewidth=1.2,
            )

    if drift_points.size == 0:
        ax.text(
            0.99,
            0.97,
            "ADWIN (delta=0.01): 0 drifts detectados (estabilidade mantida)",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            color="#4d5966",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.85},
        )

    ax.set(
        title="Evolução do erro durante o teste online",
        xlabel="Ciclo",
        ylabel="MAE (%) — média móvel de 15 ciclos",
        xlim=(cycles[0], cycles[-1]),
    )
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    output_path = FIGURES_DIR / "02_evolucao_erro_drift.png"
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_cost_performance(metrics: pd.DataFrame) -> Path:
    metrics = metrics.set_index("Estratégia").loc[list(STRATEGIES)]
    x = np.arange(len(STRATEGIES))
    width = 0.62
    colors = [color for _, color in STRATEGIES.values()]

    fig, (mae_ax, time_ax) = plt.subplots(1, 2, figsize=(12, 5.5))

    mae_values = metrics["MAE (%)"].to_numpy(dtype=float)
    mae_bars = mae_ax.bar(x, mae_values, color=colors, width=width)
    mae_ax.bar_label(mae_bars, fmt="%.3f", padding=3, fontsize=9)
    mae_ax.set_xticks(x, SHORT_LABELS, rotation=15, ha="right")
    mae_ax.set(
        title="Desempenho final",
        ylabel="MAE (%)",
        ylim=(0, float(mae_values.max()) * 1.18),
    )

    time_ax_right = time_ax.twinx()
    time_values = metrics["Tempo Online (s)"].to_numpy(dtype=float)
    update_values = metrics["Atualizações"].to_numpy(dtype=int)
    time_bars = time_ax.bar(
        x - width / 4,
        time_values,
        width=width / 2,
        color="#2878b5",
        label="Tempo online (s)",
    )
    update_bars = time_ax_right.bar(
        x + width / 4,
        update_values,
        width=width / 2,
        color="#e58b24",
        label="Atualizações",
    )
    time_ax.bar_label(time_bars, fmt="%.1f", padding=3, fontsize=8)
    time_ax_right.bar_label(update_bars, fmt="%d", padding=3, fontsize=8)
    time_ax.set_xticks(x, SHORT_LABELS, rotation=15, ha="right")
    time_ax.set(
        title="Custo operacional",
        ylabel="Tempo online (s)",
        ylim=(0, max(1.0, float(time_values.max()) * 1.2)),
    )
    time_ax_right.set_ylabel("Número de atualizações", color="#b66d17")
    time_ax_right.set_ylim(0, max(1.0, float(update_values.max()) * 1.2))
    time_ax_right.spines["top"].set_visible(False)
    time_ax_right.grid(False)
    time_ax.legend(
        [time_bars, update_bars],
        ["Tempo online (s)", "Atualizações"],
        frameon=False,
        loc="upper left",
    )

    fig.suptitle("Trade-off entre desempenho e custo", fontsize=14)
    fig.tight_layout()
    output_path = FIGURES_DIR / "03_tradeoff_custo_desempenho.png"
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    _configure_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    training_history, metrics, simulation_history = _load_inputs()

    output_paths = [
        plot_learning_curve(training_history),
        plot_drift_errors(simulation_history),
        plot_cost_performance(metrics),
    ]
    for output_path in output_paths:
        print(output_path.resolve())


if __name__ == "__main__":
    main()