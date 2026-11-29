# 03 — Implementação

**Objetivo:** definir a arquitetura do código, os contratos entre módulos, a
estratégia de testes e as regras de reprodutibilidade. O código é um artefato do
projeto, não um detalhe.

**Status (2026-11-28):** P0–P4 concluídos; P5 em piloto (MLP sobre features
causais, sem TGN/TGAT/PINT); P6 concluído (E1/E6 e figuras de E1).

---

## 0. Restrições do ambiente (medidas em 2026-11-28)

| Item | Situação | Consequência |
|---|---|---|
| Python do núcleo | 3.14.3 no `.venv/`, só stdlib + pytest/hypothesis/networkx | Núcleo e checagens determinísticas |
| Python neural | 3.12.10 no `venv312/`, com NumPy, Matplotlib e Torch CPU | Extensão neural e figuras |
| CPU | Ryzen 5 5500U, 6C/12T | Prototipagem e experimentos pequenos viáveis |
| RAM | 15,4 GB | Limitar datasets grandes; usar streaming |
| GPU | AMD Radeon integrada, sem CUDA | Treino pesado em nuvem (Colab/Kaggle/cloud) |
| SO | Windows | Cuidado com `multiprocessing` (spawn), caminhos e wheels |
| Dados | nenhum baixado | Começar por synthetic; reais depois |

**Decisão D12:** o ambiente de produção é Python 3.11 ou 3.12, com PyTorch CPU.
O Python 3.14 fica apenas para o núcleo, que não depende de NumPy/PyTorch.

**Estado do `venv312/` (2026-11-28):** Python 3.12.10, `numpy 2.5.5`,
`matplotlib 3.11.2`, `torch 2.15.0+cpu` (`torch.cuda.is_available() == False`),
`pytest 9.2.0`, `hypothesis 6.170.23`, `networkx 3.7`. O ambiente é ignorado
pelo Git. `scripts/00_check_env.py` verifica versões e imports; a suíte completa
passa com `360 passed`.

---

## 1. Stack

| Camada | Escolha | Justificativa |
|---|---|---|
| Linguagem | Python 3.11/3.12 | Ecossistema de GNN, PyTorch, PyG |
| Tensores/autograd | PyTorch (CPU + CUDA em nuvem) | Padrão da literatura |
| Grafos | PyG (se instalar no Windows) ou PyTorch puro | TGN/TGAT; fallback sem `torch-scatter` |
| Álgebra | NumPy, SciPy | Bitsets, matrizes esparsas, Laplaciano |
| Oráculo | NetworkX | Dominadores e alcançabilidade para testes |
| Dados | Pandas/Polars | Pré-processamento; Polars para arquivos grandes |
| Config | Hydra/OmegaConf ou YAML + dataclasses | Experimentos reproduzíveis |
| Tracking | MLflow local ou W&B (opcional) | Runs, métricas, artefatos |
| Testes | pytest, Hypothesis | Unitários e property-based |
| Qualidade | ruff, black, mypy (moderado) | Consistência |
| Docs | MkDocs ou Sphinx | API e guias |

**Decisão D13:** implementar TGN/TGAT em PyTorch puro se o PyG não instalar
limpo no Windows. A arquitetura é simples o suficiente (`index_add`, `scatter`
manual) e evita uma dependência frágil. PINT provavelmente exige reimplementação;
validar contra os resultados do artigo antes de usar como baseline.

---

## 2. Estrutura do repositório

```
Rethinking-.../
├── references/                  # PDFs (não versionar? ver §8)
├── plans/                       # este conjunto
├── docs/
│   ├── definitions.md           # memo formal (T0)
│   ├── notation.md
│   └── decisions/               # ADRs
├── tgbiconn/
│   ├── __init__.py
│   ├── temporal_graph.py        # EventStream, janelas, splits
│   ├── expansion.py             # D_ev, D_es, mapeamentos
│   ├── reachability.py          # BFS temporal, alcançabilidade, última partida
│   ├── dominators.py            # idom no DAG, cortes de evento/transição
│   ├── incremental.py           # dominadores incrementais (inserção ordenada)
│   ├── biconnectivity.py        # cortes de evento/ator/transição, certificados
│   ├── features.py              # matrizes de distância/dominância
│   ├── synthetic.py             # geradores e rótulos exatos
│   ├── data.py                  # download/carregamento dos reais
│   ├── models/
│   │   ├── tgn.py
│   │   ├── tgat.py
│   │   ├── pint.py
│   │   └── temporal_gd_attention.py
│   ├── training/
│   │   ├── loop.py
│   │   ├── losses.py
│   │   └── splits.py
│   └── evaluation/
│       ├── metrics.py
│       ├── link_prediction.py
│       └── stratification.py
├── scripts/
│   ├── 00_check_env.py
│   ├── 01_build_oracle.py
│   ├── 02_synthetic_scale.py
│   ├── 03_train_synthetic.py
│   ├── 04_train_real.py
│   └── 05_ablations.py
├── tests/
│   ├── test_temporal_graph.py
│   ├── test_reachability.py
│   ├── test_dominators.py
│   ├── test_biconnectivity.py
│   ├── test_incremental.py
│   └── test_models.py
├── configs/
│   ├── synthetic/
│   ├── real/
│   └── ablations/
├── results/
│   ├── metrics/                 # JSON/CSV (versionar)
│   └── figures/                 # PNG/PDF (versionar)
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

**Regra:** `notebooks/` não contém lógica de método. Se um número só existe no
notebook, ele está no lugar errado. Notebooks, se existirem, apenas chamam
`tgbiconn` e leem `results/metrics/`.

---

## 3. Contratos dos módulos

### 3.1 `EventStream`

```python
@dataclass(frozen=True)
class Event:
    u: int
    v: int
    t: float
    x: np.ndarray | None = None
    eid: int = -1

class EventStream:
    def __init__(self, events: Sequence[Event], num_actors: int): ...
    def window(self, t0: float, t1: float) -> "EventStream": ...
    def split(self, fractions=(0.70, 0.15, 0.15)) -> tuple["EventStream", ...]: ...
    def actor_timeline(self, v: int) -> np.ndarray: ...
    def to_dag(self, delta: float, kind: str = "event") -> "TimeExpandedGraph": ...
```

Invariantes: eventos ordenados por `(t, eid)`; `u != v`; `t` finito; `eid`
único.

### 3.2 `TimeExpandedGraph`

```python
class TimeExpandedGraph:
    num_nodes: int
    arcs: np.ndarray            # (M, 2), int32
    node_to_event: np.ndarray   # -1 para super-nós/estados
    event_to_node: np.ndarray
    source: int
    sink: int
    def topological_order(self) -> np.ndarray: ...
    def remove_node(self, node: int) -> "TimeExpandedGraph": ...
```

Invariantes: DAG (verificar em teste); ordem topológica compatível com tempo;
mapeamento bidirecional evento ↔ nó.

### 3.3 `Reachability`

```python
def earliest_arrival(dag, source, delta) -> np.ndarray: ...
def latest_departure(dag, sink, delta) -> np.ndarray: ...
def reachable_from(dag, source) -> np.ndarray: ...        # bitset
def reachability_matrix(dag, sources) -> np.ndarray: ...  # bitset (n_sources, n)
```

### 3.4 `Dominators`

```python
def immediate_dominators(dag, source) -> np.ndarray: ...  # idom[v], -1 se inalcançável
def dominator_tree(dag, source) -> nx.DiGraph: ...
def dominates(idom, v, w) -> bool: ...
def internal_nodes(idom) -> set[int]: ...                 # cortes de evento
def incremental_update(tree, dag, new_arcs) -> "DominatorTree": ...
```

### 3.5 `Biconnectivity`

```python
def event_cuts(dag, sources) -> set[int]: ...
def actor_cuts(stream, dag, sources, exact=True) -> set[int]: ...
def transition_cuts(dag, sources) -> set[tuple[int, int]]: ...
def certificate(dag, source, target, cut) -> list[Event] | None: ...
def persistence(stream, window, step) -> dict[int, float]: ...
```

### 3.6 `Features`

```python
def earliest_arrival(stream, source, delta=inf) -> list[float | None]: ...
def latest_departure(stream, target, delta=inf) -> list[float | None]: ...
def dominance_features(stream, source, delta=inf) -> dict[int, dict[str, set]]: ...
def criticality_scores(stream, delta=inf) -> dict[str, object]: ...
def kappa_flow(stream, delta, source, target, actor) -> float: ...
def kappa_table(stream, delta, source, target) -> dict[int, float]: ...
```

`earliest_arrival` marca a fonte com `-inf` e atores inalcançáveis com `None`.
`latest_departure` conta o primeiro evento do caminho e exclui o caminho vazio.
`criticality_scores` conta pares alcançáveis separados por cada evento e
transição; `reachable_pairs` é o denominador. `kappa_flow` usa Dinic com
node-splitting: capacidade 1 nos eventos incidentes ao ator e `K+1` nos demais
nós, com fluxo limitado a `K+1`; o resultado é `∞` quando passa de `K`. É
auditoria, não o algoritmo de produção.

### 3.7 Modelos

```python
class TemporalGDAttention(nn.Module):
    def forward(self, batch, distance_features) -> torch.Tensor: ...
```

Todos os modelos recebem o mesmo `batch` e o mesmo conjunto de features; a
diferença é quais features usam. Isso permite ablações limpas.

---

## 4. Fases de implementação

| Fase | Entrega | Critério de aceite |
|---|---|---|
| P0 | Ambiente 3.11/3.12, `EventStream`, oráculo de força bruta | 100 grafos pequenos com rótulos exatos |
| P1 | `D_ev`/`D_es`, BFS temporal, alcançabilidade | Igualdade com oráculo em alcançabilidade |
| P2 | Dominadores DAG + LT; cortes de evento | 100% de concordância com oráculo |
| P3 | Cortes de ator (exato pequeno, aproximado médio), features | Curva de erro da aproximação medida |
| P4 | Incremental (inserção) + benchmark | Igualdade com recomputação; speedup medido |
| P5 | Modelos TGN/TGAT/PINT e Temporal GD-Attention | Reproduzir um resultado pequeno de Souza et al. |
| P6 | Experimentos E1–E6, pacote, docs | Números reproduzíveis por um comando |

**Gate de engenharia:** P0–P2 precisam estar estáveis antes de qualquer treino.
Um bug no oráculo contamina os rótulos e invalida o projeto.

**Status (2026-11-25):** P0–P3 concluídos; P4 concluído para inserção em ordem
`(t, eid)`; P5 e P6 pendentes.

---

## 5. Testes

### 5.1 Unitários

- `EventStream`: janela, split, ordenação, atores.
- `DAG`: aciclicidade, ordem topológica, mapeamentos.
- `Reachability`: caminho direto, caminho com espera, inalcançável, `Δ=0`,
  `Δ=∞`.
- `Dominators`: cadeia, estrela, diamante, grafo com dois caminhos.
- `Biconnectivity`: exemplos e não-exemplos de `01_fundamentacao_teorica.md`.

### 5.2 Property-based (Hypothesis)

- Gerar grafos temporais aleatórios pequenos; comparar com oráculo.
- Invariantes: transitividade, árvore de dominadores, equivalência
  `D_ev`/`D_es`, incremental == recomputação.
- Fuzz de timestamps (empates, negativos, muito próximos).

### 5.3 Integração

- Pipeline completo em um grafo sintético de 100 eventos: do CSV ao JSON de
  resultados.
- Treino de 1 época em um dataset minúsculo; verificar que loss e métricas
  fazem sentido.
- Split causal: nenhum evento de validação/teste tem timestamp menor que o
  último de treino.

### 5.4 Regressão

- Golden files: grafos pequenos com rótulos e features esperados; qualquer
  mudança de algoritmo que altere o resultado quebra o teste.
- Snapshot de resultados de benchmark (tempo pode variar; correção não).

### 5.5 Performance

- `pytest-benchmark` ou script próprio; comparar com baseline.
- Não rodar benchmark pesado no CI; rodar localmente e versionar o JSON.

**Cobertura:** ≥ 80% nos módulos centrais (`reachability`, `dominators`,
`biconnectivity`); não perseguir 100% em código de plot.

---

## 6. Reprodutibilidade

- **Seed:** uma seed por run, registrada no config e no JSON.
- **Determinismo:** ordenar eventos por `(t, eid)`; evitar `set` iteration;
  `torch.use_deterministic_algorithms(True)` quando possível.
- **Config:** YAML versionado; hash do config no resultado.
- **Dados:** manifesto com `sha256`, número de eventos, intervalo temporal,
  número de atores; script de download idempotente.
- **Resultado:** JSON com `config`, `seed`, `git_commit`, `timestamp`, `metrics`,
  `per_class`, `runtime`, `hardware`.
- **Comando:** todo resultado tem um comando reproduzível no README do
  experimento.
- **Ambiente:** `requirements.txt` com versões pinadas; `pip freeze` no pacote
  final.

**Regra:** nenhum número digitado à mão em artigo, slide ou README. Se o número
não está em `results/metrics/`, ele não existe.

---

## 7. CI

GitHub Actions, jobs:

1. **lint:** `ruff`, `black --check`, `mypy` (não bloqueante no início).
2. **test:** `pytest` em CPU, sem dados grandes; fixtures pequenas.
3. **docs:** build do MkDocs/Sphinx.
4. **package:** `pip install -e .` em ambiente limpo.

Não rodar treino no CI. Rodar um smoke test de 1 evento para garantir que os
imports funcionam.

---

## 8. Dados e versionamento

- **Não versionar** datasets brutos; usar scripts de download e manifesto.
- **Versionar** fixtures pequenas (`tests/fixtures/`) e resultados JSON.
- `references/` pode ser versionado se o tamanho for aceitável (~1,7 MB); caso
  contrário, manter no `.gitignore` e documentar.
- `results/figures/` versionado se as figuras forem usadas em artigo/relatório.
- Checkpoints de modelo: não versionar; guardar em storage externo ou gerar de
  novo.

---

## 9. Riscos de implementação

| ID | Risco | Mitigação |
|---|---|---|
| I1 | PyG/torch-scatter não instala no Windows | PyTorch puro; testar cedo |
| I2 | PINT oficial indisponível ou incompatível | Reimplementar e validar contra números do artigo |
| I3 | Oráculo lento demais | Limitar a `N ≤ 50`; paralelizar; cachear |
| I4 | Bug silencioso em dominadores incrementais | Igualdade com recomputação em fuzz |
| I5 | Vazamento temporal | Teste de split; auditoria de features |
| I6 | Resultados não reproduzem | Config/seed/hash; container; freeze |
| I7 | Escopo de código grande demais | Biblioteca mínima primeiro; scripts depois |

---

## 10. Critérios de aceite

- [x] `python scripts/00_check_env.py` passa em ambiente limpo
      (`venv312`, 2026-11-28).
- [ ] `pytest` verde, com ≥ 80% de cobertura nos módulos centrais.
- [ ] Pipeline completo roda em um fixture pequeno e produz JSON.
- [ ] Todo resultado tem config, seed, commit e comando.
- [ ] Nenhum dado bruto versionado; manifesto presente.
- [ ] Um colaborador consegue clonar, instalar e rodar o exemplo em < 15 min.
