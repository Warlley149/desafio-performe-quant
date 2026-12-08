# Desafio Performe Quant — Previsão Intradiária sob Mudanças de Conceito

Pipeline completo em **Python + SQLite + Deep Learning (LSTM)** desenvolvido para investigar estratégias de adaptação a mudanças de conceito (*concept drift*) em séries temporais financeiras intradiárias do mini-índice (`WIN$N`).

## Estrutura do Projeto

```text
DESAFIO QUANT PERFORME/
├── Dados-XY-Legendas/              # Dados brutos locais (não versionados)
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
```

## Diferenciais Técnicos Implementados

* **Persistência Relacional (SQLite + Índices):** Os dados brutos são ingeridos em banco relacional local (`serie_x` e `serie_y`) com índices compostos em `(CICLO, Data)`, preservando os arquivos CSV originais em modo somente leitura.
* **Auditoria e Correção Cronológica via SQL:** Os arquivos originais possuem registros em ordem temporal invertida dentro de cada ciclo (`18:15` até `09:00`). O pipeline corrige a sequência diretamente via consulta SQL (`ORDER BY CICLO ASC, Data ASC`) antes de montar os tensores.
* **Comparação Justa e Baseline Científico:** Todas as estratégias (`Estática`, `Online Contínua` e `ADWIN`) partem exatamente dos mesmos pesos iniciais da LSTM e são contrastadas com um *baseline* de retorno zero (`0%`), isolando erro de magnitude (`MAE`) de poder direcional.
* **Governança e Privacidade:** O arquivo `.gitignore` bloqueia o versionamento dos CSVs brutos, PDFs do processo seletivo e artefatos binários pesados, mantendo o repositório leve, reproduzível (`requirements.txt`) e em conformidade com a confidencialidade dos dados.

## Como Executar

1. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```

2. Execute os scripts na ordem numérica:
   ```bash
   python src/01_ingestao_banco.py
   python src/02_preparacao_dados.py
   python src/03_treino_base.py
   python src/04_simulacao_drift.py
   python src/05_graficos_relatorio.py
   ```

## Principais Resultados (Ciclos 601–957)

| Estratégia | MAE (%) | RMSE (%) | Acerto Direcional (%) | Atualizações | Tempo Online (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (Retorno 0) | 0,5360 | 1,1109 | 0,28% | 0 | 0,00 |
| LSTM Estática | 0,5560 | 1,1209 | 51,54% | 0 | 0,33 |
| LSTM Online Contínua | 0,6824 | 1,2355 | 47,62% | 357 | 73,25 |
| LSTM + ADWIN (δ = 0,01) | 0,5560 | 1,1209 | 51,54% | 0 | 16,63 |