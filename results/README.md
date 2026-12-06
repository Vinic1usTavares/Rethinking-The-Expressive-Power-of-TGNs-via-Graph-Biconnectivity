# Resultados

Os arquivos versionados aqui são determinísticos: nenhum guarda tempo de
execução. Os benchmarks ficam em `results/raw/` porque o tempo depende da
máquina.

| Arquivo | Conteúdo | Comando |
|---|---|---|
| `metrics/examples_R1_R10.json` | rótulos dos 13 casos do memo, com testemunha, hash e comparação com o esperado | `scripts/01_verify_examples.py` |
| `metrics/random_checks.json` | 100 streams aleatórios contra o oráculo e 100 grafos estáticos contra `networkx` | `scripts/02_random_checks.py` |
| `metrics/features_checks.json` | κ por fluxo contra o oráculo, criticalidade contra força bruta e distâncias de R4/R5/R10 | `scripts/08_features_check.py` |
| `metrics/actor_approximation.json` | recall da aproximação conservadora de cortes de ator, por `Δ`, e tabela dos exemplos | `scripts/04_approximation_error.py` |
| `metrics/incremental_checks.json` | 100 sequências com comparação da árvore e dos cortes após cada inserção | `scripts/05_incremental_check.py` |

Tudo junto:

```
.\venv\Scripts\python.exe scripts\00_check_all.py
```

Benchmarks (gravam em `results/raw/`):

```
.\venv\Scripts\python.exe scripts\03_scale_benchmark.py
.\venv\Scripts\python.exe scripts\06_incremental_benchmark.py
```

## O que cada checagem cobre

- **R1–R10:** conjunto global e conjunto do par destacado para cortes de ator,
  evento e transição; testemunhas; cortes triviais; `κ` em R1 e R3.
- **random_checks:** eventos e transições contra o oráculo; cortes de ator exatos
  contra o oráculo; aproximação conservadora como subconjunto; `idom` contra
  `networkx.immediate_dominators`; redução T1 contra
  `networkx.articulation_points`.
- **features_checks:** `κ` por fluxo contra `oracle.kappa` em 40 streams e
  `Δ ∈ {0,1,∞}`; criticalidade contra a contagem por remoção de evento/transição;
  `dominance_features` contra `dominators.source_cuts`; chegadas mais cedo e
  partidas mais tarde nos exemplos R4, R5 e R10; tabela `κ` de R1 e R3.
- **actor_approximation:** a conservadora nunca produz falso positivo; o número
  reportado é o recall (cortes exatos recuperados). Em 200 streams, ficou entre
  0,76 e 0,79. R1 é o único exemplo do memo em que ela perde um corte.
- **incremental_checks:** a árvore de dominadores e os cortes da fonte batem com
  a recomputação depois de cada inserção; 100 sequências, todas as fontes e
  `Δ ∈ {0,1,∞}`. O benchmark em `raw/` mede o ganho contra reconstruir o DAG.

## Resultados neurais (Python 3.12)

| Arquivo | Conteúdo | Comando |
|---|---|---|
| `metrics/e1_runs.json` | 10 runs do E1 (5 seeds × 2 folds), histórico de treino e métricas por run | `scripts/15_e1_evaluation.py` |
| `metrics/e1_pair_evaluation.json` | E1-pair: agregado sem S9, por família, por fold e S9 à parte | `scripts/16_consolidate_e1.py` |
| `metrics/e1_global_evaluation.json` | E1-global: mesma estrutura do E1-pair | `scripts/16_consolidate_e1.py` |
| `metrics/e1_consolidated_report.json` | relatório único com config, folds, tarefas e resumo | `scripts/16_consolidate_e1.py` |
| `metrics/e1_baselines.json` | baselines triviais (all-negative, all-positive, melhor constante) e estrutural (ator conservador + evento exato) por família/tarefa | `scripts/19_e1_baselines.py` |
| `metrics/e1_s5_control.json` | controle in-distribution do S5 com `order` e `delta` no mesmo `Δ` (14/2/4, 5 seeds) | `scripts/20_e1_s5_control.py` |
| `metrics/e6_delta_robustness.json` | sensibilidade dos rótulos a `Δ` e ajuste do modelo no mesmo `Δ`, 40 grafos (S1/S2/S4/S5), split disjunto e 3 seeds | `scripts/17_e6_robustness.py` |

E1 usa 120 grafos: S1/S2/S4 com 20 estruturas cada e split 14/3/3; S5 e S9 com
hold-out 2-fold por mecanismo/lado; S9 fora do agregado. Os agregados agora vêm
em duas formas: ponderada por grafo (47,9% pair, 27,4% global, sem S9) e macro por
família (74,7% pair, 43,3% global), com ICs de cluster bootstrap sobre grafos de
teste únicos (S1/S2/S4 têm apenas 3 grafos únicos cada; S5 tem 20). O macro é o
agregado mais seguro, mas o S5 domina 10 dos 19 grafos de teste não-S9 por run.
S9-global é uma checagem de teorema (sem IC): o overfit de 40 variantes dá 5,0%
médio e no máximo 15,0%, nunca 100%, consistente com a prova. S9-pair tem rótulos
`{actors: ∅, events: {0}}` idênticos nos dois lados, então 0% ali não mede
separação. O S5 usa `Δ=∞` em `order` e `Δ=2` em `delta`, então o hold-out
estrito mistura transferência de mecanismo com mudança de `Δ`; ver
`plans/04_dados_e_experimentos.md` §4 e o controle in-distribution em
`e1_s5_control.json`.

E6 varia apenas `Δ`: não mede robustez/transferência entre `Δ`. `Δ=0` degenera
(rótulos de par vazios) e `Δ=5 ≡ Δ=∞` porque a maior espera é 4; o modelo é
treinado e testado no mesmo `Δ`. Jitter temporal e eventos espúrios/ausentes,
previstos no plano, não foram executados.

Figuras de E1 (PNG 300 dpi + PDF, geradas só a partir dos JSONs acima):

| Arquivo | Conteúdo |
|---|---|
| `figures/e1_accuracy_by_task.*` | acurácia exata por tarefa, com IC 95% de cluster bootstrap |
| `figures/e1_accuracy_by_family.*` | acurácia por família com ICs de Wilson; S9 em painel separado, sem barras de erro |
| `figures/e1_f1_actor_event.*` | F1 de ator e de evento por tarefa |
| `figures/e1_training_curves.*` | loss e acurácia por época, média ± desvio entre runs (treino/validação de S1/S2/S4) |
| `figures/e1_s9_counterexample.*` | S9 global por lado e distribuição de desfechos |

```
.\venv312\Scripts\python.exe scripts\18_e1_figures.py
```

## O que ainda não está coberto

- Inserções fora de ordem temporal (exigem reprocessamento parcial).
- Dominadores de grupo (T12) e a complexidade exata do corte de ator.
- TGN/TGAT/PINT e Temporal GD-WL; o piloto atual é um MLP sobre features
  causais, sem message passing.

## Ambiente

O núcleo roda no `.venv/` (Python 3.14.3) com `pytest`, `hypothesis` e
`networkx`; usa apenas a biblioteca padrão, e `networkx` aparece só nas
checagens diferenciais. A extensão neural e as figuras usam o `venv312/`
(Python 3.12.10, NumPy, Matplotlib e Torch CPU). O benchmark de escala é de uma
máquina Ryzen 5 5500U com 15,4 GB de RAM, sem CUDA; os tempos não devem ser
lidos como limite do algoritmo.
