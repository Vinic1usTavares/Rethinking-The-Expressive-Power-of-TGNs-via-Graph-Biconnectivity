# Plans — Biconectividade Temporal em TGNs

Planos do projeto de mestrado **“Gargalos Temporais em Temporal Graph Networks:
Estendendo a Biconectividade via Distâncias Temporais e Árvores de Dominadores”**.
O repositório usa o nome em inglês *Rethinking the Expressive Power of TGNs via
Graph Biconnectivity*.

O objetivo central não é apenas treinar mais um modelo, mas **construir uma base
sólida para a generalização dos conceitos de biconectividade para grafos
temporais**: definições que se reduzam ao caso estático, caracterizações
algorítmicas, resultados de impossibilidade para TGNs existentes e, só então, uma
arquitetura que recupere a expressividade com custo viável. O núcleo do projeto
de disciplina é a fundação (definições + oráculo + algoritmos); a arquitetura e
os experimentos em dados reais são extensões.

- **Documento-semente:** `references/Gargalos_Temporais_em_Temporal_Graph_Networks__Estendendo_a_Biconectividade_via_Distâncias_Temporais_e_Árvores_de_Dominadores.pdf`
  (Brandão & Santos). É uma proposta de disciplina, usada aqui como semente; o
  escopo abaixo é o do projeto de mestrado.
- **Artigo-base:** `references/2301.09505v3.pdf` — Zhang, Luo, Wang & He.
  *Rethinking the Expressive Power of GNNs via Graph Biconnectivity*. ICLR 2023.
- **Estado:** plano inicial, 2026-11-17. O memo `docs/definitions.md` existe;
  nenhum código foi escrito; o repositório tem `references/`, `plans/` e `docs/`
  e nenhum commit.

---

## Mapa dos planos

| Arquivo | Pergunta que responde | Quando atualizar |
|---|---|---|
| [`00_plano_geral.md`](00_plano_geral.md) | Qual é o programa, os work packages, os gates e os entregáveis? | A cada gate e a cada mudança de escopo |
| [`01_fundamentacao_teorica.md`](01_fundamentacao_teorica.md) | O que é “biconectividade temporal”, quais definições candidatas existem e quais teoremas precisam ser provados? | Quando uma definição ou teorema for fechado |
| [`02_algoritmos_e_complexidade.md`](02_algoritmos_e_complexidade.md) | Como calcular dominadores, cortes e features de forma exata e incremental? | Quando um algoritmo for implementado ou refutado |
| [`03_implementacao.md`](03_implementacao.md) | Como organizar o código, os contratos, os testes e a reprodutibilidade? | A cada novo módulo ou mudança de stack |
| [`04_dados_e_experimentos.md`](04_dados_e_experimentos.md) | Quais dados, baselines, métricas e protocolos validam o projeto? | Antes e depois de cada campanha experimental |
| [`05_escrita_e_publicacoes.md`](05_escrita_e_publicacoes.md) | Como a pesquisa vira relatório, apresentação e, opcionalmente, artigo? | A cada entrega escrita |
| [`06_bibliografia_comentada.md`](06_bibliografia_comentada.md) | O que cada referência fornece, o que não fornece e o que falta ler? | A cada leitura nova |
| [`07_riscos_e_cronograma.md`](07_riscos_e_cronograma.md) | O que pode dar errado, qual o plano B e como o tempo é distribuído? | Mensalmente e em cada gate |

**Trilha de leitura:** `00 → 01 → 02 → 03 → 04 → 05 → 06 → 07`.
Para um colaborador novo: `00`, `01` e `06`. Antes de rodar um experimento:
`04` e `07`.

---

## Convenções

- `[ ]` pendente, `[~]` em andamento, `[x]` concluído, `[!]` bloqueado.
- `D#` decisão (revisável, mas registrada), `H#` hipótese falsificável,
  `T#` teorema ou obrigação de prova, `G#` gate go/no-go, `R#` risco,
  `E#` experimento, `C#` contribuição.
- “Hipótese” é uma afirmação que pode ser derrubada por um experimento ou
  contraexemplo. “Decisão” é uma escolha de engenharia ou de definição.
- Nenhum número entra em artigo, slide ou README sem um arquivo de resultado
  correspondente (JSON/CSV) e um comando reproduzível.

---

## Estado atual (2026-11-23)

| Item | Situação |
|---|---|
| Referências | 2 PDFs em `references/`; falta Souza et al. (2022) |
| Código | `tgbiconn/` com stream, alcançabilidade, oráculo, dominadores (estáticos e incrementais), cortes de ator, aproximação e features temporais |
| Testes | 268 passando; checagens aleatórias, de escala, de features e de incremental em `scripts/` |
| Resultados | 5 JSON determinísticos em `results/metrics/`; benchmarks em `results/raw/` |
| Planos | esta pasta |
| Git | `main` sincronizado com `origin/main`; `references/` versionado |
| Python | 3.14.4 no `venv/`, com pytest/hypothesis/networkx; núcleo só com stdlib |
| Hardware | Ryzen 5 5500U (6C/12T), 15,4 GB RAM, GPU integrada AMD Radeon, **sem CUDA** |
| Dados | nenhum baixado |

O hardware é relevante: o plano assume **CPU-first** e uso de GPU em nuvem
(Colab/Kaggle/cloud) para treinos pesados. Detalhes em `03_implementacao.md`.

---

## Decisões iniciais

| ID | Decisão | Consequência |
|---|---|---|
| D0 | O objeto primário é o **stream de eventos** `(u,v,t)`; o DAG de expansão temporal é a ponte computacional | Toda definição precisa dizer como é interpretada no DAG |
| D1 | **Dominadores** são a estrutura primária; biconectividade é derivada via remoção/alcançabilidade | Evita importar Tarjan não-dirigido sem prova |
| D2 | Três granularidades: **evento**, **ator** e **transição** | O caso estático se recupera no nível de ator (corte de grupo), não no nível de evento |
| D3 | **Teoria antes de arquitetura** | Nenhuma rede é treinada antes de T1–T4 estarem fechados |
| D4 | Ground truth **exato** em grafos pequenos; aproximação só com limite de erro | Evita “detecção de gargalo” sem rótulo confiável |
| D5 | Splits **causais** (treino/validação/teste por tempo), sem vazamento | Comparabilidade com TGN/TGAT/PINT |
| D6 | **CPU-first**; GPU em nuvem para campanhas pesadas | O plano cabe no hardware disponível |
| D7 | Todo resultado em JSON + config + seed; nenhum número digitado à mão | Reprodutibilidade e auditoria |
| D8 | Planos são documentos vivos; cada gate atualiza o status | Evita plano de gaveta |
| D9 | DAG canônico: `D_ev` é adotado como canônico para alcançabilidade e cortes. A equivalência com `D_es` continua pendente e não pode ser assumida | Exige provar a equivalência de alcançabilidade entre as construções |
| D10 | A noção global primária é a **existencial** (existe fonte que separa), não a universal | É a que se reduz ao estático (T1); a universal vira métrica secundária |
| D11 | Block-cut tree temporal: B1 (árvore de dominadores) é entregável; B2 (2-conectividade dirigida) é pesquisa; B3 (2-conectividade temporal semântica) é stretch | Não apostar o núcleo do projeto em B3 |
| D12 | Ambiente de produção em Python 3.11/3.12, não 3.14 | Compatibilidade com PyTorch/PyG |
| D13 | Fallback para PyTorch puro se PyG/torch-scatter não instalar no Windows | Reduz dependência frágil |
| D14 | Núcleo em Python 3.14 com stdlib; ambiente 3.11/3.12 só para a extensão neural | Evita instalar PyTorch antes de precisar |
| D15 | "Corte trivial" é atributo do par testemunha (grau 1 na fonte ou no alvo), não do evento | Mantém o conjunto de cortes e separa o rótulo |
| D16 | Oráculo devolve conjunto global e consulta por par | As tabelas do memo usam as duas leituras |

---

## Glossário mínimo

- **Evento:** tupla `e=(u,v,t)`, eventualmente com atributos `x_e`.
- **Ator:** vértice `u` ou `v` de um evento.
- **Caminho time-respecting:** sequência de eventos em que o destino de um é a
  origem do próximo e os tempos não decrescem, com espera máxima `Δ`.
- **Janela:** intervalo `W=[t0,t1]` em que a alcançabilidade é considerada.
- **DAG de expansão temporal:** grafo acíclico com nós para eventos (e/ou
  estados ator-tempo) e arestas que representam transições válidas.
- **Dominador:** em um grafo de fluxo com fonte `s`, `v` domina `w` se todo
  caminho de `s` a `w` passa por `v`.
- **Articulação temporal:** ator, evento ou transição cuja remoção destrói
  alguma alcançabilidade time-respecting.
- **Block-cut tree:** árvore que liga componentes biconexas e vértices de corte
  no caso estático; generalização temporal é um problema aberto.
- **Temporal-WL:** teste de refinamento de cores para grafos temporais
  (Souza et al., 2022), base para separar o que TGNs conseguem distinguir.
- **GD-WL:** *Generalized Distance Weisfeiler-Lehman*, framework de Zhang et al.
  que injeta uma métrica de distância na agregação.
- **PINT:** arquitetura temporal provadamente expressiva de Souza et al. (2022),
  baseline mais forte da literatura para expressividade temporal.

---

## Próximos passos

1. Ler Zhang et al. (2023) inteiro e Souza et al. (2022) — este último ainda
   não está em `references/`; baixar e colocar lá se a extensão de
   expressividade for retomada.
2. Revisar `docs/definitions.md` com o orientador e fechar T1–T6.
3. [x] Implementar, em Python puro, alcançabilidade time-respecting por força
   bruta e rótulos de corte por remoção.
4. [x] Rodar os exemplos R1–R10 do memo e comparar os rótulos
   (`scripts/01_verify_examples.py`).
5. [x] Implementar o DAG `D_ev^s`, cortes de evento/transição por dominadores e
   comparar com o oráculo (`scripts/02_random_checks.py`).
6. [x] Dominadores incrementais para inserção em ordem `(t, eid)`, com igualdade
   à recomputação e benchmark (`scripts/05_incremental_check.py`,
   `scripts/06_incremental_benchmark.py`).
7. [x] Implementar features temporais: chegada mais cedo, partida mais tarde,
   dominância e criticalidade; `κ` por fluxo como auditoria
   (`scripts/08_features_check.py`).
8. [~] Medir os cortes de ator exatos em `N` da ordem de 10³
   (`scripts/03_scale_benchmark.py`); investigar dominadores de grupo (T12).
9. Construir o primeiro par sintético `T-Hourglass` × `T-Cycle` e verificar se
   o temporal-WL os distingue (extensão).
10. Criar o ambiente Python 3.11/3.12 com PyTorch CPU e PyG (extensão).
