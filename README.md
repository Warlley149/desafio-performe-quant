# Desafio Performe Quant — Previsão Intradiária sob Mudanças de Conceito

Pipeline automatizado em **Python + SQLite + Deep Learning (LSTM)** desenvolvido para investigar estratégias de adaptação a mudanças de conceito (*concept drift*) em séries temporais financeiras intradiárias do mini-índice (`WIN$N`).

## Como o Pipeline Funciona

O projeto organiza o fluxo científico de ponta a ponta em cinco etapas sequenciais:

`CSVs Brutos (Somente Leitura)` → **`SQLite` (Ingestão + Índices)** → **`SQL` (Ordenação Cronológica + Prevenção de Leakage)** → **`LSTM` (Treino Base + Pesos Fixos)** → **`Walk-Forward` (Estático vs. Online Contínuo vs. `ADWIN`)** → **Métricas e Gráficos**.

1. **Ingestão Relacional (`01`):** Lê os CSVs originais sem modificá-los e persiste os 957 ciclos nas tabelas `serie_x` (35.957 linhas) e `serie_y` (4.785 linhas) no banco SQLite, com índices compostos em `(CICLO, Data)`.
2. **Preparação Livre de Vazamento (`02`):** Corrige via SQL a ordem cronológica invertida dos dados originais (`18:15` → `09:00`), ajusta o `StandardScaler` apenas nos ciclos de treino (1–500), aplica *left-padding* (`-999.0`) e converte `Y_Close` em retorno percentual relativo.
3. **Treinamento Base (`03`):** Treina a rede neural `LSTM` com `Masking` e `EarlyStopping` (validação nos ciclos 501–600) e salva os pesos iniciais para garantir comparação justa.
4. **Simulação de Concept Drift (`04`):** Avalia em *walk-forward* nos últimos 357 pregões (ciclos 601–957) quatro abordagens: *Baseline* (retorno 0%), `LSTM Estática`, `LSTM Online Contínua` e `LSTM + ADWIN` ($\delta = 0,01$).
5. **Visualização (`05`):** Exporta as métricas consolidadas e gera três figuras analíticas em alta resolução (`300 dpi`).

## Diferenciais Técnicos Implementados

* **Persistência Relacional (SQLite + Índices):** Modelagem em banco local (`serie_x` e `serie_y`) com índices em `(CICLO, Data)`, preservando os arquivos originais intactos.
* **Auditoria Cronológica via SQL:** Detecção e correção da ordenação temporal invertida presente nos arquivos brutos diretamente na consulta `ORDER BY CICLO ASC, Data ASC`.
* **Baseline Científico e Comparação Controlada:** Todas as estratégias partem exatamente dos mesmos pesos iniciais e são contrastadas com um *baseline* de retorno zero (`0%`), isolando erro de magnitude (`MAE`) de poder direcional.
* **Governança e Privacidade:** O `.gitignore` impede o versionamento de dados brutos (CSVs), PDFs do processo seletivo e binários pesados, mantendo o repositório leve e reproduzível.

## Estrutura do Projeto

```text
DESAFIO QUANT PERFORME/
├── Dados-XY-Legendas/              # Dados brutos locais (não versionados por privacidade)
├── src/
│   ├── 01_ingestao_banco.py        # Ingestão dos CSVs no banco relacional SQLite
│   ├── 02_preparacao_dados.py      # Ordenação SQL, normalização sem leakage e padding
│   ├── 03_treino_base.py           # Arquitetura LSTM com Masking e treinamento inicial
│   ├── 04_simulacao_drift.py       # Simulação Walk-Forward: Estático vs. Online vs. ADWIN
│   └── 05_graficos_relatorio.py    # Geração das figuras analíticas em alta resolução
├── database/                       # Banco SQLite gerado localmente
├── outputs/
│   ├── figures/                    # Gráficos finais (.png)
│   ├── weights/                    # Pesos iniciais salvos da LSTM (local)
│   └── resultados_metricas.csv     # Tabela consolidada de métricas
├── main.py                         # Orquestrador automatizado do pipeline completo
├── requirements.txt                # Dependências do projeto
└── README.md                       # Documentação técnica
```

## Pré-requisito de Dados Brutos

Por privacidade e confidencialidade do processo seletivo, os arquivos CSV originais não estão versionados neste repositório. Antes de executar o código localmente, posicione os arquivos abaixo na pasta `Dados-XY-Legendas/`:

* `Dados-XY-Legendas/X_WIN$N_Period_5_Padrao_1.csv`
* `Dados-XY-Legendas/Y_WIN$N_Period_5_Padrao_1.csv`

> **Por que apenas o `Padrao_1`?** Seguindo o planejamento experimental da Seção 4.5 do artigo de referência, o `Padrao_1` (`M5`, horizonte de 5 passos) foi fixado como **configuração de referência** para isolar de forma controlada o efeito das estratégias de adaptação a *concept drift* (Estática vs. Online Contínua vs. ADWIN), evitando sobrepor efeitos de mudanças simultâneas de *timeframe*, horizonte futuro ou parâmetros dos indicadores (`Padrao_2` a `Padrao_5`).

## Diferenciais Técnicos Implementados

* **Persistência Relacional (SQLite + Índices):** Os dados brutos são ingeridos em banco relacional local (`serie_x` e `serie_y`) com índices compostos em `(CICLO, Data)`, preservando os arquivos CSV originais em modo somente leitura.
* **Auditoria e Correção Cronológica via SQL:** Os arquivos originais possuem registros em ordem temporal invertida dentro de cada ciclo (`18:15` até `09:00`). O pipeline corrige a sequência diretamente via consulta SQL (`ORDER BY CICLO ASC, Data ASC`) antes de montar os tensores.
* **Comparação Justa e Baseline Científico:** Todas as estratégias (`Estática`, `Online Contínua` e `ADWIN`) partem exatamente dos mesmos pesos iniciais da LSTM e são contrastadas com um *baseline* de retorno zero (`0%`), isolando erro de magnitude (`MAE`) de poder direcional.
* **Governança e Privacidade:** O arquivo `.gitignore` bloqueia o versionamento dos CSVs brutos, PDFs do processo seletivo e artefatos binários pesados, mantendo o repositório leve, reproduzível (`requirements.txt`) e em conformidade com a confidencialidade dos dados.

## Como Executar

1. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Execução automatizada (recomendada — roda todas as 5 etapas em sequência):**
   ```bash
   python main.py
   ```

3. **Ou execução manual etapa por etapa:**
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

### Visualizações Geradas

#### 1. Curva de Aprendizado da LSTM Base
![Curva de Aprendizado](outputs/figures/01_curva_aprendizado_base.png)

#### 2. Evolução do Erro (MAE) e Monitoramento de Concept Drift (ADWIN)
![Evolucao do Erro e ADWIN](outputs/figures/02_evolucao_erro_drift.png)

#### 3. Trade-off entre Precisão Preditiva e Custo Computacional
![Trade-off Custo e Desempenho](outputs/figures/03_tradeoff_custo_desempenho.png)