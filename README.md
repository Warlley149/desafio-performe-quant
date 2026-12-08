# Desafio Performe Quant — Previsão Intradiária sob Mudanças de Conceito

Pipeline automatizado em **Python + SQLite + Deep Learning (LSTM)** desenvolvido para investigar estratégias de adaptação a mudanças de conceito (*concept drift*) em séries temporais financeiras intradiárias do mini-índice (`WIN$N`).

## Como o Pipeline Funciona

O projeto organiza o fluxo científico de ponta a ponta em seis etapas sequenciais:

`CSVs Brutos (Somente Leitura)` → **`SQLite` (Ingestão + Índices)** → **`SQL` (Ordenação Cronológica + Prevenção de Leakage)** → **`LSTM` (Treino Base + Pesos Fixos)** → **`Walk-Forward` (Estático vs. Online Contínuo vs. `ADWIN`)** → **Métricas e Gráficos**.

1. **Ingestão Relacional (`01`):** Lê os CSVs originais sem modificá-los e persiste os 957 ciclos nas tabelas `serie_x` (35.957 linhas) e `serie_y` (4.785 linhas) no banco SQLite, com índices compostos em `(CICLO, Data)`.
2. **Preparação Livre de Vazamento (`02`):** Corrige via SQL a ordem cronológica invertida dos dados originais (`18:15` → `09:00`), ajusta o `StandardScaler` apenas nos ciclos de treino (1–500), aplica *left-padding* (`-999.0`) e converte `Y_Close` em retorno percentual relativo.
3. **Treinamento Base (`03`):** Treina a rede neural `LSTM` com `Masking` e `EarlyStopping` (validação nos ciclos 501–600) e salva os pesos iniciais para garantir comparação justa.
4. **Simulação de Concept Drift (`04`):** Avalia em *walk-forward* nos últimos 357 pregões (ciclos 601–957) quatro abordagens: *Baseline* (retorno 0%), `LSTM Estática`, `LSTM Online Contínua` e `LSTM + ADWIN` ($\delta = 0,01$).
5. **Visualização (`05`):** Exporta as métricas consolidadas e gera três figuras analíticas em alta resolução (`300 dpi`).
6. **Análise exploratória complementar (`06`):** Audita e compara as cinco bases X/Y em ciclos cronológicos, com *walk-forward* crescente, horizonte comum `h5` em pontos e *bootstrap* pareado.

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
│   ├── 05_graficos_relatorio.py    # Geração das figuras analíticas em alta resolução
│   └── 06_analise_exploratoria_complementar.py # Comparação exploratória das cinco bases X/Y
├── database/                       # Banco SQLite gerado localmente
├── outputs/
│   ├── figures/                    # Gráficos finais (.png)
│   │   └── 04_analise_complementar_xy.png # Comparação de ganhos em h5
│   ├── weights/                    # Pesos iniciais salvos da LSTM (local)
│   ├── resultados_metricas.csv     # Tabela consolidada de métricas
│   └── resultados_complementar_xy.csv # Resultados por base e modelo em h5
├── main.py                         # Orquestrador automatizado do pipeline completo
├── requirements.txt                # Dependências do projeto
└── README.md                       # Documentação técnica
```

## Pré-requisitos de Dados Brutos

Por privacidade e confidencialidade do processo seletivo, os arquivos CSV originais não estão versionados neste repositório. Antes de executar o código localmente, posicione os arquivos abaixo na pasta `Dados-XY-Legendas/`:

* `Dados-XY-Legendas/X_WIN$N_Period_5_Padrao_1.csv`
* `Dados-XY-Legendas/Y_WIN$N_Period_5_Padrao_1.csv`

> **Pipeline principal (etapas 1–5):** somente o `Padrao_1` é obrigatório. Seguindo o planejamento experimental da Seção 4.5 do artigo de referência, ele (`M5`, horizonte de 5 passos) foi fixado como **configuração de referência** para isolar o efeito das estratégias de adaptação a *concept drift*.

> **Atividade complementar (etapa 6):** são obrigatórios os dez CSVs X/Y dos padrões `Padrao_1` a `Padrao_5`. A automação verifica a presença dos arquivos antes de iniciar o pipeline e identifica claramente os arquivos ausentes.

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

2. **Execução automatizada (recomendada — roda todas as 6 etapas em sequência):**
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
   python src/06_analise_exploratoria_complementar.py
   ```

## Atividade Complementar — Análise Exploratória (`busca-padroes-xy`)

A análise usa `Y_Close` como alvo e compara os modelos nos cinco primeiros passos futuros (`h5`), em pontos do índice. O desenho aplica cinco blocos *walk-forward* crescentes (350 ciclos de teste), usa a Persistência como piso e calcula intervalos de confiança de 95% por *bootstrap* pareado. As bases compartilham X ou Y em alguns casos e, portanto, não representam replicações independentes.

**Alertas da auditoria**

* `X_Volume == 1` em aproximadamente 99,78%–99,79% das velas; quando esse alerta excede 90%, `X_Volume` e `X_OBV` são removidos automaticamente das features.
* `Padrao_2` não está conforme à legenda: X observado em 30m e Y em 5m, embora a legenda indique X em 15m e Y em 30m.
* `Padrao_3` não está conforme à legenda: X observado em 60m e Y em 5m, embora a legenda indique X em 15m e Y em 1h.

**Resultados resumidos em h5**

`Ganho` = MAE da Persistência menos MAE do modelo (pontos); valor positivo favorece o modelo. O IC 95% é da diferença pareada. `Acc. dir./classe` compara a acurácia direcional do modelo com a classe majoritária.

| Base | Modelo | MAE h5 (pts) | Ganho h5 (IC 95%, pts) | Blocos positivos | Acc. dir. / classe (%) |
| :--- | :--- | ---: | ---: | :---: | :---: |
| Padrao_1 | Persistência | 949,94 | 0,00 (0,00; 0,00) | 0/5 | 51,14 / 51,14 |
| Padrao_1 | Ridge | 936,61 | 13,33 (-4,40; 31,92) | 3/5 | 54,29 / 51,14 |
| Padrao_1 | RandomForest | 946,88 | 3,06 (-13,72; 20,13) | 3/5 | 53,14 / 51,14 |
| Padrao_1 | GradientBoosting | 956,64 | -6,70 (-26,74; 12,84) | 1/5 | 54,86 / 51,14 |
| Padrao_2* | Persistência | 949,94 | 0,00 (0,00; 0,00) | 0/5 | 51,14 / 51,14 |
| Padrao_2* | Ridge | 942,56 | 7,38 (-10,78; 24,52) | 3/5 | 58,00 / 51,14 |
| Padrao_2* | RandomForest | 944,78 | 5,15 (-10,31; 20,20) | 4/5 | 52,00 / 51,14 |
| Padrao_2* | GradientBoosting | 955,53 | -5,59 (-22,52; 11,72) | 3/5 | 52,29 / 51,14 |
| Padrao_3* | Persistência | 949,94 | 0,00 (0,00; 0,00) | 0/5 | 51,14 / 51,14 |
| Padrao_3* | Ridge | 949,73 | 0,21 (-14,62; 14,59) | 2/5 | 54,86 / 51,14 |
| Padrao_3* | RandomForest | 948,69 | 1,25 (-12,47; 16,08) | 2/5 | 50,00 / 51,14 |
| Padrao_3* | GradientBoosting | 949,62 | 0,31 (-15,48; 15,56) | 2/5 | 51,71 / 51,14 |
| Padrao_4 | Persistência | 949,94 | 0,00 (0,00; 0,00) | 0/5 | 51,14 / 51,14 |
| Padrao_4 | Ridge | 936,61 | 13,33 (-4,40; 31,92) | 3/5 | 54,29 / 51,14 |
| Padrao_4 | RandomForest | 946,88 | 3,06 (-13,72; 20,13) | 3/5 | 53,14 / 51,14 |
| Padrao_4 | GradientBoosting | 956,64 | -6,70 (-26,74; 12,84) | 1/5 | 54,86 / 51,14 |
| Padrao_5 | Persistência | 949,94 | 0,00 (0,00; 0,00) | 0/5 | 51,14 / 51,14 |
| Padrao_5 | Ridge | 939,16 | 10,77 (-7,34; 29,11) | 3/5 | 56,57 / 51,14 |
| Padrao_5 | RandomForest | 947,88 | 2,06 (-14,15; 18,35) | 3/5 | 57,14 / 51,14 |
| Padrao_5 | GradientBoosting | 962,16 | -12,23 (-33,13; 7,72) | 2/5 | 52,00 / 51,14 |

*`Padrao_2` e `Padrao_3` não conformes à legenda. Nenhum modelo atende conjuntamente aos critérios predefinidos de ganho em pelo menos 3/5 blocos, IC 95% acima de zero e acurácia direcional superior à classe majoritária.*

**Conclusões para as três perguntas do desenho experimental**

1. **Resolução de X:** não é possível concluir que 15, 30 ou 60 minutos melhorem a previsão. `Padrao_2` e `Padrao_3` divergem da legenda, e os resultados observados não são evidência confiável do efeito da resolução.
2. **Horizonte:** a comparação entre `Padrao_1` e `Padrao_4` só é válida no horizonte comum `h5`; os cinco primeiros valores de `Y_Close` e X são iguais nessas bases, portanto não há evidência de mudança de previsibilidade nesse horizonte. A diferença para os 15 passos completos não é comparável diretamente em h5.
3. **Parâmetros dos indicadores:** `Padrao_4` versus `Padrao_5` não mostra evidência estatística suficiente de efeito dos parâmetros; os ICs incluem zero e nenhum modelo satisfaz os critérios em conjunto.

Os resultados avaliam erro preditivo e direção, não uma estratégia operacional; custos, *slippage* e execução não foram modelados. **Não se conclui lucratividade.**

![Analise Complementar XY](outputs/figures/04_analise_complementar_xy.png)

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