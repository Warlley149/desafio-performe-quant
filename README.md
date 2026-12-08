# Desafio Performe Quant — Previsão Intradiária sob Mudanças de Conceito

Pipeline completo em **Python + SQLite + Deep Learning (LSTM)** desenvolvido para investigar estratégias de adaptação a mudanças de conceito (*concept drift*) em séries temporais financeiras intradiárias do mini-índice (`WIN$N`).

## Estrutura do Projeto

```text
DESAFIO QUANT PERFORME/
├── Dados-XY-Legendas/              # Dados brutos locais (nao versionados)
├── src/
│   ├── 01_ingestao_banco.py        # Ingestão dos CSVs no banco relacional SQLite
│   ├── 02_preparacao_dados.py      # Ordenação SQL, normalização sem leakage e padding
│   ├── 03_treino_base.py           # Arquitetura LSTM com Masking e treinamento inicial
│   ├── 04_simulacao_drift.py       # Simulação Walk-Forward: Estático vs. Online vs. ADWIN
│   └── 05_graficos_relatorio.py    # Geração das figuras analíticas em alta resolução
├── database/                       # Banco SQLite gerado localmente
├── outputs/
│   ├── figures/                    # Gráficos finais (.png)
│   ├── weights/                    # Pesos iniciais salvos da LSTM
│   └── resultados_metricas.csv     # Tabela consolidada de métricas
└── requirements.txt                # Dependências do projeto