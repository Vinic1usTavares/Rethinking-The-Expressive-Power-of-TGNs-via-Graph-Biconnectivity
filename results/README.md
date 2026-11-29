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
| `metrics/e6_delta_robustness.json` | acurácia exata e F1 por `Δ`, com 40 grafos (S1/S2/S4/S5), split disjunto e 3 seeds de modelo | `scripts/17_e6_robustness.py` |

Os JSONs de E1 em `metrics/` são um piloto antigo (15 grafos de treino, 5 de
teste, uma seed) e serão substituídos pelo E1 de 100 grafos × 5 seeds descrito
em `plans/04_dados_e_experimentos.md`.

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
