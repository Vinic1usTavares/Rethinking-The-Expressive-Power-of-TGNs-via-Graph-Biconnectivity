# 02 — Algoritmos e complexidade

**Objetivo:** transformar as definições de `01_fundamentacao_teorica.md` em
algoritmos exatos, com análise de complexidade e estratégia de manutenção
incremental. Este plano é o elo entre a teoria e a implementação.

**Status:** propostas (3.1)–(3.7) implementadas e verificadas contra o oráculo;
features em (3.8). Dominadores de grupo (T12) e manutenção com deleção seguem em
aberto.

---

## 0. Pipeline

```
stream de eventos
   │
   ├─(1) construir DAG de expansão (eventos/estados)
   │
   ├─(2) alcançabilidade time-respecting (por fonte, por janela)
   │
   ├─(3) dominadores (por fonte) e dominadores de grupo (por ator)
   │
   ├─(4) cortes: evento, ator, transição
   │
   ├─(5) features: distância, dominância, criticalidade, persistência
   │
   └─(6) modelos e avaliação
```

As etapas (1)–(4) são determinísticas e testáveis contra força bruta. As etapas
(5)–(6) são aprendidas. A separação é deliberada: um erro em (1)–(4) contamina
tudo, e um erro em (6) não deve ser confundido com um erro de definição.

---

## 1. Construção do DAG

### 1.1 DAG de eventos (`D_ev`)

- Nó por evento.
- Para cada ator, ordenar seus eventos por tempo. Para cada evento `e_i` que
  chega em `v` e cada evento `e_j` que parte de `v` com
  `0 ≤ t_j − t_i ≤ Δ`, adicionar arco `e_i → e_j`.
- Super-fonte `s` ligada aos eventos de partida; super-sorvedouro `w` ligado aos
  eventos de chegada.

**Custo.** Ordenação `O(N log N)`; arcos `M` podem ser `O(N²)` no pior caso
(ator com muitos eventos e `Δ` grande). Na prática, `M` é controlado por `Δ` e
pela densidade. A implementação deve permitir poda por janela e por `Δ`.

### 1.2 DAG evento-estado (`D_es`)

- Nós de evento e nós de estado `(v,t)`.
- Arcos `estado(u,t) → evento(e)`, `evento(e) → estado(v,t)`, e arestas de
  espera entre estados consecutivos de um ator.
- É maior, mas torna explícita a semântica de espera e de “estado do ator”.

**Decisão:** `D_ev` é canônico para alcançabilidade, cortes de evento e cortes de
transição (por node-splitting, memo T4). `D_es` fica para quando a semântica de
espera/estado for necessária; a equivalência de alcançabilidade entre os dois é
uma obrigação separada (memo §2.5), não um pré-requisito da implementação.

### 1.3 Janela

Construir o DAG apenas com eventos em `W = [t_0,t_1]`. Para janelas deslizantes,
duas opções: (a) reconstruir a cada passo; (b) manter um DAG global e filtrar por
tempo nas consultas. A opção (b) é mais rápida para features, mas o DAG global
cresce; a opção (a) é mais simples e serve de baseline.

---

## 2. Alcançabilidade

### 2.1 Uma fonte

- **BFS temporal:** a partir de uma fonte `s`, processar eventos em ordem de
  `(t, id)`; manter o conjunto de atores alcançados e a chegada mais tardia já
  vista. Com espera máxima `Δ` finita, é a chegada tardia que domina (a restrição
  é `t_j − a ≤ Δ`); guardar a mais cedo perde caminhos. Custo `O(N)` se os eventos
  já estão ordenados.
- **Dijkstra temporal:** quando há pesos ou espera variável, `O(M log N)`.
- **Última partida:** varrer de trás para frente, análogo.

### 2.2 Todas as fontes

- Naive: `O(|S|(N+M))`.
- Bitsets: representar o conjunto de atores alcançáveis como bitset; para DAGs
  médios (`N ≤ 10^4`), `O(N·M/word)` ou `O(N²/word)`.
- Amostragem de fontes: para métricas de criticalidade, amostrar `k` fontes e
  reportar intervalo de confiança. Não é exato; deve ser rotulado como
  aproximação.

### 2.3 Consultas por par

Para `(s,w)` específicos, BFS temporal é suficiente. Para muitos pares, pré-
computar a matriz de alcançabilidade (bitset) ou usar dominadores.

---

## 3. Dominadores

### 3.1 Definição operacional

Em um grafo de fluxo `D = (N,A,r)`, `v` domina `w` se todo caminho de `r` a `w`
contém `v`. O dominador imediato `idom(w)` é o dominador de `w` mais próximo de
`w`; a árvore de dominadores é `T_r = {(idom(w), w)}`.

### 3.2 Algoritmo de Lengauer–Tarjan

- Complexidade `O((N+M) α(N,M))` (ou `O((N+M) log N)` na versão simples).
- Implementação de referência: `networkx.immediate_dominators` para oráculo em
  testes; implementação própria para produção.
- Requer numeração DFS e `semi-dominadores`; é mais complexo que a versão para
  DAG, mas serve de oráculo e para grafos com ciclos (regime periódico).

### 3.3 Algoritmo para DAG

- Processar em ordem topológica. Para `w`, `idom(w)` é o “encontro” (LCA) dos
  dominadores imediatos dos predecessores de `w` na árvore já construída.
- Custo `O(N+M)` com uma estrutura de LCA eficiente (ou `O((N+M) log N)` com
  binary lifting).
- É o algoritmo principal para `D_ev`, que é acíclico por construção.
- **Cuidado:** a ordem topológica do DAG de eventos coincide com a ordem
  temporal, mas empates de timestamp precisam de desempate determinístico.

### 3.4 Cortes de evento a partir da árvore

**Fato útil.** Em uma árvore de dominadores enraizada em `s`, `v` domina
exatamente os nós da sua subárvore. Logo, `v` é corte de evento para a fonte `s`
sse a subárvore de `v` contém algum sorvedouro `ω_w` com `w ≠ s`. Não basta ser
nó interno: um descendente que é apenas outro evento não garante que o ator de
chegada seja separado.

**Consequência.** Para uma fonte, os cortes são os nós de evento que são
ancestrais próprios de algum `ω_w` (`w ≠ s`), excluindo `r_s` e os `ω_*`. Para
todas as fontes, é a união. Isso evita testar evento por evento.

**Custo:** `O(|S|(N+M))` para todas as fontes; com bitsets/paralelização, menos
na prática. A versão exata para muitas fontes é um dos problemas abertos (P2).

### 3.5 Cortes de transição

- Em `D_ev`, uma transição é um arco. Para saber se um arco é ponte, uma opção é
  node-splitting: dividir cada nó `v` em `v_in → v_out` e transformar cortes de
  aresta em cortes de vértice.
- Alternativa: dominadores de aresta (edge dominators) diretamente.
- Custo `O(N+M)` por fonte após a transformação.

### 3.6 Cortes de ator (grupo)

Este é o ponto difícil. `v` é corte de ator se remover **todos** os eventos
incidentes a `v` destrói alguma alcançabilidade.

**Algoritmo ingênuo.** Para cada `v`, remover `S_v`, rodar BFS temporal para
todas as fontes e comparar com `R`. Custo `O(|V|·|S|·(N+M))`, inviável para
grafos grandes.

**Aproximação conservadora (rápida).** Se algum evento incidente a `v` é corte
de evento para um par que não envolve `v`, então `v` é corte de ator. Isso dá um
subconjunto dos cortes de ator, sem falsos positivos, mas com falsos negativos.

**Algoritmo por bitsets.** Para cada `v`, remover `S_v` e comparar a matriz de
alcançabilidade em bitset. Custo `O(|V|·N²/word)`; viável para `N` até alguns
milhares.

**Implementação atual.** `biconnectivity.exact_actor_cuts` faz a remoção de `S_v`
no DAG de cada fonte, com uma passada topológica por par (fonte, ator). Em
`N = 1000`, `V = 50` e `Δ = ∞` o caso denso leva dezenas de segundos; com `Δ`
pequeno o custo cai junto com o número de arcos. O gargalo é `|V|²` remoções, não
a construção do DAG.

**Erro medido.** Em 200 streams aleatórios (`scripts/04_approximation_error.py`),
o recall da conservadora ficou entre 0,76 e 0,79 para `Δ ∈ {0,1,2,∞}`. Nos
exemplos do memo, R1 é o único em que ela perde um corte: os dois caminhos são
disjuntos, então nenhum evento isolado é corte, mas o ator ainda separa.

**Formulação como corte de grupo.** `v` é corte de ator sse existe `(s,w)` tal
que `S_v` é um **dominador de conjunto** de `w` a partir de `s`. O problema:
encontrar todos os grupos `S_v` que dominam algum par. É uma variante de
“group dominators” / “set dominators”. O plano é investigar:

1. Redução a um problema de corte mínimo em rede com capacidades (cada ator é
   um grupo de nós); se o corte mínimo for 1, o ator é um corte individual.
2. Algoritmos de “2-vertex-connected components” em grafos dirigidos, adaptados
   ao DAG (Italiano et al., 2010).
3. Heurísticas exatas para DAGs com estrutura de intervalos de tempo (eventos de
   um ator são uma cadeia).

**Hipótese de trabalho:** com a matriz de alcançabilidade pré-computada, o
corte de ator exato é computável em tempo próximo de `O(|V|(N+M))` com uma
adaptação de dominadores de grupo; se não for, o projeto caracteriza a dificuldade
e propõe aproximação com garantia.

### 3.7 Dominadores existenciais versus universais

- **Universal por alvo (UT):** adicionar uma super-fonte `r` ligada a todas as
  fontes `S` e computar a árvore de dominadores. `v` domina `w` universalmente
  se está na árvore. Custo de uma execução. Isso responde “todas as fontes até
  um alvo fixo”, **não** “para cada fonte, algum alvo”.
- **Universal por fonte (US):** para cada fonte `s`, existe um alvo `w_s`
  separado por `v`. Exige quantificação por fonte; a super-fonte global não
  resolve.
- **Existencial:** `v` é corte se domina para **algum par** `(s,w)`. A
  super-fonte não resolve: ela computa a interseção, não a união. O plano é
  (a) rodar por fonte e unir; (b) adaptar algoritmos de “reachability
  articulation points”; (c) usar bitsets para união eficiente.
- **Recomendação:** reportar E como primária e UT como métrica barata. E é a que
  se reduz ao estático (T1); UT é mais forte e não se reduz. US fica para
  análise, não para produção.

### 3.8 Features temporais

Implementado em `tgbiconn/features.py` (2026-11-25).

- `earliest_arrival`: uma passada nos eventos alcançáveis; a fonte recebe `-inf`
  e atores inalcançáveis recebem `None`.
- `latest_departure`: passada reversa no DAG de eventos; conta o primeiro evento
  do caminho e exclui o caminho vazio.
- `dominance_features`: reexporta `source_cuts` por alvo, para uso como feature.
- `criticality_scores`: conta quantos pares alcançáveis cada evento e cada
  transição separa; `reachable_pairs` é o denominador.
- `kappa_flow`/`kappa_table`: corte mínimo de vértices no DAG, com capacidade 1
  nos eventos incidentes ao ator e `K+1` nos demais nós, fluxo limitado a `K+1`;
  resultado acima de `K` vira `∞`. Custo `O(|V|²·MF)` para a tabela; é auditoria
  do oráculo, não o algoritmo de produção.

A checagem `scripts/08_features_check.py` compara `κ` com `oracle.kappa` em 40
streams e `Δ ∈ {0,1,∞}`, a criticalidade com a contagem por remoção e as
distâncias com os exemplos R4, R5 e R10. Saída em
`results/metrics/features_checks.json`.

---

## 4. Manutenção incremental

### 4.1 Inserção apenas (stream crescente)

O DAG cresce por inserção de eventos e arcos. A árvore de dominadores pode ser
atualizada incrementalmente:

- **Ramalingam–Reps (1994):** algoritmo incremental para grafos de fluxo
  redutíveis; atualiza a árvore após inserção de arestas.
- **Georgiadis et al. (2016):** estudo experimental e algoritmos para dominadores
  dinâmicos; referência para implementação e comparação.
- **Custo alvo:** total `O(NM)` para `N` inserções, como na proposta; medir o
  amortizado por evento e comparar com recomputação.
- **DAG específico:** a ordem topológica é estável sob inserção de eventos com
  timestamp maior; isso simplifica a atualização. Inserções fora de ordem
  (eventos atrasados) exigem reprocessamento parcial.

**Implementado (2026-11-23).** `incremental.IncrementalDominators` recebe
eventos em ordem `(t, eid)`. Como o evento novo só tem arcos de entrada e um
arco para `ω_head(e)`, o idom muda apenas no próprio evento e nesse sorvedouro;
os demais nós são preservados. O custo por inserção é o número de arcos de
entrada vezes a altura da árvore. Inserções fora de ordem e `eid` repetido são
rejeitados.

Medido com `scripts/06_incremental_benchmark.py` (uma fonte, inserções uma a
uma): o ganho contra reconstruir o DAG e recalcular o idom ficou entre ~160× e
~5400× nas configurações de 200 a 2000 eventos. A verificação de igualdade está
em `scripts/05_incremental_check.py` (100 sequências, todas as fontes e
`Δ ∈ {0,1,∞}`) e em `tests/test_incremental.py`.

### 4.2 Janela deslizante (inserção + expiração)

Deleção é o caso difícil. Opções, em ordem de complexidade:

1. **Recomputação periódica por épocas:** a cada `B` eventos, reconstruir o DAG
   e as árvores. Custo amortizado `O((N/B)(N+M))`; simples e robusto.
2. **Rollback/segment tree sobre o tempo:** construir uma árvore de segmentos
   com os intervalos de validade dos eventos; processar offline com DFS e
   rollback. Funciona para conectividade, mas dominadores não têm uma estrutura
   incremental com rollback trivial. Investigar.
3. **Dominadores dinâmicos com deleção:** literatura existe para casos
   específicos (grafos redutíveis, atualizações em lote), mas não há solução
   simples e geral. Tratar como problema de pesquisa (P3), não como requisito de
   engenharia.
4. **Janela com “lazy deletion”:** manter eventos expirados, mas marcá-los; só
   reconstruir quando a fração expirada passa de um limiar. Aproximação
   controlada.

### 4.3 Mudança no conjunto de fontes

Se `S` muda (por exemplo, atores ativos no início da janela), a árvore universal
muda. A árvore existencial é uma união; pode ser atualizada adicionando/removendo
fontes. O plano é medir o custo de recomputar versus atualizar.

---

## 5. Estruturas de dados e memória

- **CSR** para adjacência do DAG; arrays de eventos ordenados por tempo.
- **Timeline por ator:** lista de eventos de cada ator, com busca binária por
  tempo.
- **Fenwick/segment tree** para consultas de janela e contagem de eventos.
- **Bitsets** (`numpy.uint64`) para alcançabilidade e comparação de conjuntos.
- **Hash map** de `(ator, tempo)` para estados, quando necessário.
- **Memória alvo:** `O(N+M)`, com `N` eventos e `M` transições. O DAG de estados
  pode ser maior; evitar construí-lo se `D_ev` basta.
- **Streaming:** não manter todos os eventos se a janela é fixa; manter apenas
  `W` e um buffer de reconstrução.

---

## 6. Complexidade alvo

| Operação | Alvo | Observação |
|---|---|---|
| Construir `D_ev` | `O(N log N + M)` | ordenação + arcos |
| Alcançabilidade de uma fonte | `O(N+M)` | eventos ordenados |
| Alcançabilidade de todas as fontes | `O(|S|(N+M))` | bitsets/paralelo na prática |
| Dominadores de uma fonte (DAG) | `O(N+M)` | LCA |
| Dominadores de uma fonte (geral) | `O((N+M) α)` | Lengauer–Tarjan |
| Cortes de evento (todas as fontes) | `O(|S|(N+M))` | união de ancestrais de `ω_w` |
| Cortes de ator (ingênuo) | `O(|V|·|S|·(N+M))` | uma remoção por ator, todas as fontes |
| Cortes de ator (bitset) | `O(|V|·N²/word)` | médios |
| Inserção incremental | `O(NM)` total | Ramalingam–Reps/Georgiadis |
| Feature por janela | `O(k²)` | `k` = atores ativos |
| Memória | `O(N+M)` | sem matriz densa |

**Meta de engenharia:** processar `10^5`–`10^6` eventos em minutos, não horas,
em CPU; medir e reportar. Se o alvo não for atingido, reduzir o escopo para
`10^4`–`10^5` e declarar.

---

## 7. Correção e validação

### 7.1 Oráculo de força bruta

Para grafos pequenos (`N ≤ 50`, `|V| ≤ 10`):

- Para cada evento `e`: remover `e`, rodar BFS temporal para todos os pares,
  comparar com `R`; se houver diferença, `e` é corte.
- Para cada ator `v`: remover `S_v`, repetir.
- Para cada transição `a`: remover `a`, repetir.
- Guardar os rótulos em JSON, com seed e hash do grafo.

### 7.2 Testes de propriedade

- `R` é reflexiva; **não** é transitiva em geral (contraexemplo R10 do memo) e
  **não** é simétrica (contraexemplo R7).
- A árvore de dominadores é uma árvore; a raiz domina todos os alcançáveis.
- `v` domina `w` sse `v` é ancestral de `w` na árvore.
- Todo corte de evento é ancestral próprio de algum `ω_w` com `w ≠ s` na árvore
  de dominadores da fonte.
- A atualização incremental produz a mesma árvore que a recomputação após cada
  inserção.
- Invariância a deslocamento temporal e a renomeação de atores.

Implementados em `tests/test_reachability.py`, `test_dominators.py`,
`test_biconnectivity.py` e `test_edge_cases.py`. A parte incremental continua
pendente.

### 7.3 Testes diferenciais

- Comparar a implementação de dominadores com `networkx.immediate_dominators`
  em grafos estáticos dirigidos.
- Comparar `D_ev` e `D_es` na alcançabilidade.
- Comparar o algoritmo de DAG com Lengauer–Tarjan em DAGs e em grafos com ciclos
  (onde o de DAG não se aplica; deve levantar erro, não dar resposta errada).

### 7.4 Casos de borda

- Grafo vazio; um evento; eventos simultâneos; `Δ=0`; `Δ=∞`; atores isolados;
  eventos repetidos; self-loops (excluídos); janela sem eventos; fonte
  inalcançável; grafo desconexo.

---

## 8. Benchmarks de escala

| Experimento | Tamanho | O que mede |
|---|---|---|
| Escala sintética | `N = 10², 10³, 10⁴, 10⁵, 10⁶` | tempo/memória de construção, alcançabilidade, dominadores |
| Densidade | `M/N = 1, 10, 100` | sensibilidade ao número de transições |
| Janela | `|W| = 10, 10², 10³, 10⁴` | custo por janela e persistência |
| Incremental | `N` inserções | speedup vs recomputação; tempo amortizado |
| Dados reais | Wikipedia/Reddit/MOOC/LastFM | pré-processamento e custo por época |

Resultados em `results/metrics/` (JSON) e figuras em `results/figures/`.
Nenhum número digitado à mão.

---

## 9. Engenharia

- **Prototipagem:** Python puro + NumPy para o oráculo e os primeiros testes.
- **Hot loops:** Numba, Cython ou C++/Rust via `pybind11` quando o perfil
  mostrar necessidade. Não otimizar antes de medir.
- **Paralelismo:** fontes independentes podem rodar em processos; usar
  `multiprocessing`/`joblib` com cuidado no Windows (spawn).
- **Bitsets:** `numpy` com `uint64`; comparar matrizes por XOR/popcount.
- **Determinismo:** desempate de timestamps por id; seeds fixas; ordem estável.
- **Perfil:** `cProfile`, `py-spy`, `memray`; registrar no relatório de
  eficiência.

---

## 10. Riscos e planos B

| ID | Risco | Plano B |
|---|---|---|
| A1 | `M` explode em atores com muitos eventos e `Δ` grande | Poda por janela; limitar `Δ`; amostrar transições |
| A2 | All-sources é caro demais | Bitsets para médios; amostragem de fontes para grandes; reportar aproximação |
| A3 | Cortes de ator exatos são caros ou difíceis | Começar por evento (tratável) e por aproximação conservadora; grupo como pesquisa |
| A4 | Deleção inviabiliza streaming | Recomputação por épocas; declarar limitação; medir o custo |
| A5 | Bug silencioso no incremental | Igualdade com recomputação em todos os testes; fuzz |
| A6 | Python lento | Numba/C++ apenas nos gargalos; benchmarks antes/depois |

---

## 11. Critérios de aceite

- [x] Oráculo de força bruta implementado e validado em 100 grafos pequenos
      (`scripts/02_random_checks.py`).
- [x] Dominadores de uma fonte corretos em DAG e em grafo geral (diferencial com
      NetworkX).
- [x] Cortes de evento corretos contra o oráculo em 100% dos casos.
- [x] Curva de erro da aproximação de ator medida; recall entre 0,76 e 0,79 em
      200 streams aleatórios (`scripts/04_approximation_error.py`).
- [x] Cortes de ator: aproximação conservadora sem falsos positivos e versão
      exata no DAG; a medição em `N = 10³` está em `scripts/03_scale_benchmark.py`.
      Dominadores de grupo (T12) continuam em aberto.
- [x] Atualização incremental idêntica à recomputação após cada inserção em 100
      sequências aleatórias (`scripts/05_incremental_check.py`,
      `tests/test_incremental.py`).
- [~] Benchmark de escala com curvas de tempo e speedup; falta a curva de
      memória (`scripts/03_scale_benchmark.py`, `scripts/06_incremental_benchmark.py`).
- [x] Relatório de complexidade e de limitações em `results/README.md`.
