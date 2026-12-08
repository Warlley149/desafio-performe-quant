from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "Dados-XY-Legendas"
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
DATE_FORMAT = "%Y.%m.%d %H:%M:%S"

BASES = ["Padrao_1", "Padrao_2", "Padrao_3", "Padrao_4", "Padrao_5"]
STATUS_LEGENDA = {
    "Padrao_1": "Conforme",
    "Padrao_2": "Nao conforme (X=30m, Y=5m)",
    "Padrao_3": "Nao conforme (X=60m, Y=5m)",
    "Padrao_4": "Conforme",
    "Padrao_5": "Conforme",
}

# Walk-Forward de 5 blocos crescentes (350 ciclos de teste: 607 a 957)
BLOCKS = [(0, 607, 677), (0, 677, 747), (0, 747, 817), (0, 817, 887), (0, 887, 957)]

REQUIRED_X_COLUMNS = {
    "CICLO",
    "Data",
    "X_Close",
    "X_Volume",
    "X_OBV",
    "X_MMRapida",
    "X_MMLenta",
}
REQUIRED_Y_COLUMNS = {"CICLO", "Data", "Y_Close"}


def extrair_features_e_auditoria(base: str):
    x_path = DATA_DIR / f"X_WIN$N_Period_5_{base}.csv"
    y_path = DATA_DIR / f"Y_WIN$N_Period_5_{base}.csv"
    missing = [path.name for path in (x_path, y_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Arquivos CSV ausentes para {base}: {', '.join(missing)}"
        )

    df_x = pd.read_csv(x_path, sep=";")
    df_y = pd.read_csv(y_path, sep=";")
    missing_x = REQUIRED_X_COLUMNS.difference(df_x.columns)
    missing_y = REQUIRED_Y_COLUMNS.difference(df_y.columns)
    if missing_x or missing_y:
        raise ValueError(
            f"Colunas obrigatórias ausentes em {base}: "
            f"X={sorted(missing_x)}, Y={sorted(missing_y)}"
        )

    df_x["Data"] = pd.to_datetime(df_x["Data"], format=DATE_FORMAT)
    df_y["Data"] = pd.to_datetime(df_y["Data"], format=DATE_FORMAT)
    df_x = df_x.sort_values(["CICLO", "Data"], kind="stable")
    df_y = df_y.sort_values(["CICLO", "Data"], kind="stable")

    x_cycles = pd.Index(df_x["CICLO"].unique())
    y_cycles = pd.Index(df_y["CICLO"].unique())
    if not x_cycles.equals(y_cycles):
        raise ValueError(f"{base}: X e Y devem conter os mesmos ciclos.")

    # Auditoria: sobreposicao temporal e alerta de Volume/OBV
    x_max = df_x.groupby("CICLO")["Data"].max()
    y_min = df_y.groupby("CICLO")["Data"].min()
    sobreposicoes = int((x_max >= y_min).sum())
    pct_vol_1 = float((df_x["X_Volume"] == 1).mean() * 100.0)
    auto_drop = pct_vol_1 > 90.0

    drop_cols = ["CICLO", "Data"] + (["X_Volume", "X_OBV"] if auto_drop else [])
    feat_cols = [c for c in df_x.columns if c not in drop_cols]

    x_groups = {c: g for c, g in df_x.groupby("CICLO")}
    y_groups = {c: g for c, g in df_y.groupby("CICLO")}
    ciclos = sorted(x_groups.keys())
    y_lengths = {len(y_groups[c]) for c in ciclos}
    if not y_lengths or min(y_lengths) < 5:
        raise ValueError(f"{base}: cada ciclo de Y precisa ter ao menos 5 velas.")
    if len(y_lengths) != 1:
        raise ValueError(f"{base}: todos os ciclos de Y devem ter o mesmo horizonte.")

    X_rows, Y_h5_pts, Y_full_pts, ref_close = [], [], [], []
    for c in ciclos:
        gx, gy = x_groups[c], y_groups[c]
        vals = gx[feat_cols].values
        last_close = gx["X_Close"].iloc[-1]
        if not np.isfinite(last_close) or last_close == 0:
            raise ValueError(f"{base}: X_Close inválido no ciclo {c}.")

        feats = []
        for idx, col in enumerate(feat_cols):
            arr = vals[:, idx]
            if col in ["X_Close", "X_MMRapida", "X_MMLenta"]:
                arr = ((arr - last_close) / last_close) * 100.0
            feats.extend([
                arr[-1],
                np.mean(arr),
                np.std(arr),
                (arr[-1] - arr[0]) / max(len(arr) - 1, 1),
            ])

        close_arr = gx["X_Close"].values
        day_ret = ((close_arr[-1] - close_arr[0]) / close_arr[0]) * 100.0
        day_rng = ((np.max(close_arr) - np.min(close_arr)) / close_arr[0]) * 100.0
        feats.extend([day_ret, day_rng, len(close_arr)])

        X_rows.append(feats)
        yc = gy["Y_Close"].values
        Y_h5_pts.append(yc[:5])
        Y_full_pts.append(yc)
        ref_close.append(last_close)

    X_mat = np.asarray(X_rows, dtype=np.float64)
    ref_arr = np.asarray(ref_close, dtype=np.float64)
    Y_h5_delta = np.asarray(Y_h5_pts, dtype=np.float64) - ref_arr[:, None]
    Y_full_delta = np.asarray(Y_full_pts, dtype=np.float64) - ref_arr[:, None]

    return X_mat, Y_h5_delta, Y_full_delta, sobreposicoes, pct_vol_1, auto_drop


def paired_bootstrap_ci(err_base, err_model, n_boot=2000, seed=42):
    if len(err_base) != len(err_model) or len(err_base) == 0:
        raise ValueError("Bootstrap pareado exige vetores não vazios de mesmo tamanho.")
    rng = np.random.default_rng(seed)
    diff = err_base - err_model
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def get_models():
    return {
        "Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=100.0)),
        "RandomForest": lambda: RandomForestRegressor(
            n_estimators=150, max_depth=5, min_samples_leaf=10, random_state=42, n_jobs=-1
        ),
        "GradientBoosting": lambda: GradientBoostingRegressor(
            n_estimators=80, max_depth=3, learning_rate=0.03, subsample=0.8, random_state=42
        ),
    }


def gerar_grafico(res_df: pd.DataFrame):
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
    labels = [
        "Padrao_1\n(Conforme)",
        "Padrao_2*\n(Não conf.)",
        "Padrao_3*\n(Não conf.)",
        "Padrao_4\n(Conforme)",
        "Padrao_5\n(Conforme)",
    ]
    ridge = res_df[res_df["Modelo"] == "Ridge"]
    rf = res_df[res_df["Modelo"] == "RandomForest"]
    gb = res_df[res_df["Modelo"] == "GradientBoosting"]

    r_gain = ridge["Ganho_h5_pts"].values
    r_lo = ridge["IC95_Lo"].values
    r_hi = ridge["IC95_Hi"].values
    yerr = [r_gain - r_lo, r_hi - r_gain]

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    x = np.arange(len(labels))
    w = 0.2

    ax.bar(
        x - 1.5 * w,
        np.zeros(len(labels)),
        w,
        label="Persistência",
        color="#6c757d",
        zorder=3,
    )
    ax.bar(
        x - 0.5 * w,
        r_gain,
        w,
        label="Ridge (IC 95%)",
        color="#2878b5",
        yerr=yerr,
        capsize=4,
        error_kw={"ecolor": "#4d5966", "elinewidth": 1.1},
        zorder=3,
    )
    ax.bar(
        x + 0.5 * w,
        rf["Ganho_h5_pts"].values,
        w,
        label="RandomForest",
        color="#e58b24",
        zorder=3,
    )
    ax.bar(
        x + 1.5 * w,
        gb["Ganho_h5_pts"].values,
        w,
        label="GradientBoosting",
        color="#32936f",
        zorder=3,
    )
    ax.axhline(0, color="#343a40", linewidth=1.0, linestyle="--", zorder=4)

    ax.set_title(
        "Atividade Complementar (busca-padroes-xy): Ganho vs. Persistência em h5 (Pontos)",
        fontsize=12,
        fontweight="bold",
        color="#343a40",
        pad=18,
    )
    ax.set_ylabel("Ganho de MAE vs. Persistência (pontos)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", zorder=0)
    gains = res_df["Ganho_h5_pts"].to_numpy(dtype=float)
    lower = min(float(gains.min()), float(r_lo.min()), 0.0)
    upper = max(float(gains.max()), float(r_hi.max()), 0.0)
    margin = max((upper - lower) * 0.12, 1.0)
    ax.set_ylim(lower - margin, upper + margin)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=4)

    fig.tight_layout()
    fig_path = FIG_DIR / "04_analise_complementar_xy.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return fig_path


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    resultados = []
    for base in BASES:
        X, Y_h5, Y_full, overlaps, pct_vol_1, auto_drop = extrair_features_e_auditoria(base)
        if overlaps != 0:
            raise ValueError(
                f"Vazamento temporal detectado em {base}: "
                f"{overlaps} ciclos com sobreposição entre X e Y."
            )
        if len(X) != BLOCKS[-1][-1]:
            raise ValueError(
                f"{base}: esperado {BLOCKS[-1][-1]} ciclos; encontrados {len(X)}."
            )

        test_start = BLOCKS[0][1]
        Y_h5_test = Y_h5[test_start:]
        Y_full_test = Y_full[test_start:]

        err_pers_h5 = np.mean(np.abs(Y_h5_test), axis=1)
        err_pers_full = np.mean(np.abs(Y_full_test), axis=1)
        y_dir_true = (Y_h5_test[:, -1] > 0).astype(int)
        maj_acc = max(y_dir_true.mean(), 1 - y_dir_true.mean()) * 100.0

        resultados.append({
            "Base": base,
            "Legenda": STATUS_LEGENDA[base],
            "Pct_Vol_1": round(pct_vol_1, 2),
            "Auto_Drop_Vol_OBV": auto_drop,
            "Modelo": "Persistencia (Piso)",
            "MAE_h5_pts": round(err_pers_h5.mean(), 2),
            "Ganho_h5_pts": 0.0,
            "IC95_Lo": 0.0,
            "IC95_Hi": 0.0,
            "Blocos_Pos": "0/5",
            "MAE_Full_pts": round(err_pers_full.mean(), 2),
            "Dir_Acc_h5_%": round(maj_acc, 2),
            "Maj_Class_%": round(maj_acc, 2),
            "Padrao_Comprovado": "Piso",
        })

        for m_name, m_fn in get_models().items():
            preds_h5_all, preds_full_all, block_gains = [], [], []
            for tr_s, tr_e, te_e in BLOCKS:
                X_tr, X_te = X[tr_s:tr_e], X[tr_e:te_e]
                n_steps = Y_full.shape[1]
                pred_full = np.zeros((len(X_te), n_steps))
                for step in range(n_steps):
                    model = m_fn()
                    model.fit(X_tr, Y_full[tr_s:tr_e, step])
                    pred_full[:, step] = model.predict(X_te)

                pred_h5 = pred_full[:, :5]
                preds_h5_all.append(pred_h5)
                preds_full_all.append(pred_full)
                block_gains.append(np.mean(np.abs(Y_h5[tr_e:te_e])) - np.mean(np.abs(Y_h5[tr_e:te_e] - pred_h5)))

            preds_h5_all = np.vstack(preds_h5_all)
            preds_full_all = np.vstack(preds_full_all)

            err_mod_h5 = np.mean(np.abs(Y_h5_test - preds_h5_all), axis=1)
            err_mod_full = np.mean(np.abs(Y_full_test - preds_full_all), axis=1)
            gain_mean, ci_lo, ci_hi = paired_bootstrap_ci(err_pers_h5, err_mod_h5)
            pos_blocks = sum(1 for g in block_gains if g > 0)
            dir_acc = ((preds_h5_all[:, -1] > 0).astype(int) == y_dir_true).mean() * 100.0
            found = (pos_blocks >= 3) and (ci_lo > 0) and (dir_acc > maj_acc)

            resultados.append({
                "Base": base,
                "Legenda": STATUS_LEGENDA[base],
                "Pct_Vol_1": round(pct_vol_1, 2),
                "Auto_Drop_Vol_OBV": auto_drop,
                "Modelo": m_name,
                "MAE_h5_pts": round(err_mod_h5.mean(), 2),
                "Ganho_h5_pts": round(gain_mean, 2),
                "IC95_Lo": round(ci_lo, 2),
                "IC95_Hi": round(ci_hi, 2),
                "Blocos_Pos": f"{pos_blocks}/5",
                "MAE_Full_pts": round(err_mod_full.mean(), 2),
                "Dir_Acc_h5_%": round(dir_acc, 2),
                "Maj_Class_%": round(maj_acc, 2),
                "Padrao_Comprovado": "SIM" if found else "Nao",
            })

    res_df = pd.DataFrame(resultados)
    csv_path = OUT_DIR / "resultados_complementar_xy.csv"
    res_df.to_csv(csv_path, index=False)
    fig_path = gerar_grafico(res_df)

    print("\n=== ANALISE EXPLORATORIA COMPLEMENTAR (busca-padroes-xy) ===")
    print(res_df[["Base", "Legenda", "Modelo", "MAE_h5_pts", "Ganho_h5_pts", "IC95_Lo", "IC95_Hi", "Blocos_Pos", "Dir_Acc_h5_%", "Padrao_Comprovado"]].to_string(index=False))
    print(f"\nCSV salvo em: {csv_path}")
    print(f"Grafico salvo em: {fig_path}")


if __name__ == "__main__":
    main()