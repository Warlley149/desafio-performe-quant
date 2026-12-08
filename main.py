import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Dados-XY-Legendas"

ARQUIVOS_OBRIGATORIOS = [
    DATA_DIR / "X_WIN$N_Period_5_Padrao_1.csv",
    DATA_DIR / "Y_WIN$N_Period_5_Padrao_1.csv",
]
ARQUIVOS_COMPLEMENTARES = [
    DATA_DIR / f"{xy}_WIN$N_Period_5_{base}.csv"
    for base in [f"Padrao_{i}" for i in range(1, 6)]
    for xy in ("X", "Y")
]

ETAPAS = [
    ("1/6 - Ingestao no Banco SQLite", "src/01_ingestao_banco.py"),
    ("2/6 - Preparacao de Dados e Tensores", "src/02_preparacao_dados.py"),
    ("3/6 - Treinamento da LSTM Base", "src/03_treino_base.py"),
    ("4/6 - Simulacao Walk-Forward e ADWIN", "src/04_simulacao_drift.py"),
    ("5/6 - Geracao dos Graficos Analiticos", "src/05_graficos_relatorio.py"),
    (
        "6/6 - Analise Exploratoria Complementar (5 bases)",
        "src/06_analise_exploratoria_complementar.py",
    ),
]


def verificar_pre_requisitos() -> None:
    verificacoes = [
        ("Etapas 1–5 (configuracao de referencia Padrao_1)", ARQUIVOS_OBRIGATORIOS),
        ("Etapa 6 (analise complementar; Padrao_1 a Padrao_5)", ARQUIVOS_COMPLEMENTARES),
    ]
    faltantes = []
    for etapa, arquivos in verificacoes:
        ausentes = [
            str(arq.relative_to(BASE_DIR)) for arq in arquivos if not arq.is_file()
        ]
        if ausentes:
            faltantes.append((etapa, ausentes))

    if faltantes:
        print("\n[ERRO] Arquivos CSV obrigatorios nao encontrados:")
        for etapa, arquivos in faltantes:
            print(f"\n  {etapa}:")
            for item in arquivos:
                print(f"    - {item}")
        print(
            "\nAdicione os CSVs originais na pasta 'Dados-XY-Legendas/' "
            "e execute novamente."
        )
        sys.exit(1)


def executar_pipeline() -> None:
    print("=" * 65)
    print("  PIPELINE AUTOMATIZADO - DESAFIO PERFORME QUANT (LSTM + ADWIN)")
    print("=" * 65)

    verificar_pre_requisitos()

    tempos = []
    inicio_total = time.perf_counter()

    for nome, caminho_rel in ETAPAS:
        script_path = BASE_DIR / caminho_rel
        print(f"\n>>> Executando etapa {nome} ({caminho_rel})...")
        t0 = time.perf_counter()

        resultado = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(BASE_DIR),
            check=False,
        )

        duracao = time.perf_counter() - t0
        if resultado.returncode != 0:
            print(f"\n[ERRO] Falha na etapa '{nome}' (codigo {resultado.returncode}). Pipeline interrompido.")
            sys.exit(resultado.returncode)

        tempos.append((nome, duracao))
        print(f"[OK] Etapa concluida em {duracao:.2f}s.")

    tempo_total = time.perf_counter() - inicio_total

    print("\n" + "=" * 65)
    print("  RESUMO DA EXECUCAO")
    print("=" * 65)
    for nome, duracao in tempos:
        print(f"  {nome:<42} {duracao:>8.2f}s")
    print("-" * 65)
    print(f"  {'TEMPO TOTAL DO PIPELINE':<42} {tempo_total:>8.2f}s")
    print("=" * 65)
    print("\nArtefatos atualizados em:")
    print("  - database/performe_quant.db")
    print("  - outputs/resultados_metricas.csv")
    print("  - outputs/resultados_complementar_xy.csv")
    print("  - outputs/figures/*.png\n")


if __name__ == "__main__":
    executar_pipeline()