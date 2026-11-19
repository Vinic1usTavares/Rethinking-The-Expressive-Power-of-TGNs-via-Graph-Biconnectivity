# 06 — Bibliografia comentada

**Objetivo:** registrar o que cada referência fornece, o que ela **não** fornece e
como ela entra no projeto. Uma bibliografia anotada evita a releitura e expõe as
lacunas.

**Status:** parcial. A proposta-semente foi lida integralmente; Zhang et al.
(2023) foi lido no texto principal e em apêndices selecionados. As demais
referências estão anotadas a partir de título/abstract e precisam de leitura
completa.

---

## 0. Como usar

Para cada referência, responder:

1. **Claim:** qual é a afirmação central?
2. **Método:** como ela sustenta a afirmação (prova, experimento, survey)?
3. **Evidência:** quais teoremas/tabelas/números importam?
4. **Limitação:** o que ela não cobre?
5. **Uso:** onde entra no projeto (definição, baseline, algoritmo, escrita)?
6. **Lacuna:** o que ainda falta e pode virar contribuição.

Priorizar leitura em três passes: (i) abstract/intro/conclusão; (ii) figuras,
teoremas e tabelas; (iii) reconstrução da prova/experimento. Só o terceiro passe
gera fichamento completo.

---

## 1. Referências centrais

### 1.1 Zhang, Luo, Wang & He (2023) — *Rethinking the Expressive Power of GNNs via Graph Biconnectivity*

**Arquivo:** `references/2301.09505v3.pdf` (ICLR 2023; arXiv 2301.09505v3).

**Claim.** A maioria das GNNs não resolve problemas de biconectividade porque a
agregação local não vê distância global. GD-WL, que injeta uma métrica de
distância na agregação, resolve todos os problemas de biconectividade; uma
implementação tipo Transformer (Graphormer-GD) preserva a expressividade.

**Definições.** Vértice de corte, aresta de corte, componentes biconexas
`BCCV/BCCE`, block cut-vertex tree e block cut-edge tree. Tarjan resolve tudo em
`Θ(|V|+|E|)`.

**Teoremas principais.**

- **3.1:** SC-WL (GSN) com qualquer conjunto de subestruturas não resolve
  nenhum problema de biconectividade; contraexemplos de tamanho `O(n)`.
- **3.2:** DSS-WL com *node marking* identifica vértices e arestas de corte; o
  ego-network sem marking e o DS-WL não.
- **4.1:** SPD-WL é totalmente expressivo para edge-biconnectivity (arestas de
  corte e BCETree).
- **4.2:** RD-WL é totalmente expressivo para vertex-biconnectivity (vértices de
  corte e BCVTree).
- **4.3:** SPD + RD (GD-WL) resolve ambos.
- **4.4:** Graphormer-GD é no máximo tão expressivo quanto GD-WL e, com funções
  e número de cabeças/camadas adequados, tão expressivo quanto.
- **4.5:** 2-FWL é mais poderoso que SPD-WL e RD-WL.
- **4.6:** 2-FWL é totalmente expressivo para biconectividade.
- **4.7:** RD-WL é estritamente mais poderoso que SPD-WL em grafos
  distance-regular; empata com 2-FWL nessa classe.

**Experimentos.**

- Synthetic de detecção de cut vertex/cut edge: GCN 51,5%/62,4%; GAT
  52,0%/62,8%; GIN 53,9%/63,1%; GSN 60,1%/70,7%; Graphormer 76,4%/84,5%;
  Graphormer-GD **100%/100%**; sem RD, 83,3%/100%.
- ZINC: Graphormer-GD com MAE 0,081±0,009 (subset) e 0,025±0,004 (full),
  502.793 parâmetros, ~12,5 s.
- Custo: GD-WL `Θ(n²)` tempo e `Θ(n)` espaço por iteração; DSS-WL `Θ(nm)` tempo
  e `Θ(n²)` espaço. Pré-processamento SPD `O(nm)`, RD `O(n³)`.

**O que reusar.**

- A estratégia de prova por contraexemplos (Fig. 2 e Examples C.9/C.10).
- A formulação de GD-WL e a equação de atenção (Eq. 5).
- O protocolo graph-level exato da Tabela 2.
- A estrutura de “teorema de expressividade + implementação + experimento”.

**O que não cobre (lacuna do projeto).**

- Grafos temporais, alcançabilidade assimétrica, janelas, espera.
- Cortes de grupo no nível de ator.
- Manutenção incremental.
- Distância temporal (que muda a cada evento).
- Block-cut tree temporal.

**Uso no projeto:** ponto de partida teórico e metodológico; baseline estático;
fonte dos contraexemplos a temporalizar.

---

### 1.2 Brandão & Santos — proposta-semente

**Arquivo:** `references/Gargalos_Temporais_em_Temporal_Graph_Networks__Estendendo_a_Biconectividade_via_Distâncias_Temporais_e_Árvores_de_Dominadores.pdf`.

**Claim.** TGNs de message passing local não detectam “gargalos temporais”
(nós/eventos cuja remoção quebra a alcançabilidade time-respecting). A
generalização correta da biconectividade passa por dominadores no DAG de
expansão temporal, com atualização incremental.

**Pergunta.** TGNs existentes aprendem esses gargalos? Uma variante de atenção
informada por distância/dominância (Temporal GD-Attention) recupera a
expressividade com custo incremental viável?

**Objetivos.** (1) formalizar cortes temporais via dominadores; (2) construir
contraexemplos temporais; (3) implementar Temporal GD-Attention com DAG
incremental; (4) validar em synthetic e link prediction.

**Metodologia.** Expansão temporal; dominadores relativos a `(s,[t0,t1])`;
manutenção incremental (Ramalingam–Reps/Georgiadis); prova de negatividade para
TGNs; atenção com distância de chegada mais cedo + profundidade de dominância.

**Experimentos.** E1 detecção de gargalo; E2 ablações; E3 link prediction em
Wikipedia/Reddit/MOOC/LastFM; E4 estudo de caso SocioPatterns.

**O que a proposta acerta.** A conexão com dominadores, a assimetria, a
necessidade de incrementalidade, o protocolo synthetic + real.

**O que a proposta deixa em aberto (e o projeto deve fechar).**

- A definição de “nó que domina” não distingue evento de ator; o caso estático
  só se recupera no nível de ator, e como **corte de grupo**.
- Não há prova de que o temporal-WL falha; é uma hipótese.
- Não há análise de complexidade do all-sources.
- Não há definição de block-cut tree temporal.
- Não há protocolo estatístico nem critérios de aceite.

**Uso no projeto:** documento de intenção; o plano do projeto expande e
reorganiza.

---

## 2. Fundamentos

| Referência | O que fornece | Limitação | Uso |
|---|---|---|---|
| Lengauer & Tarjan (1979) | Algoritmo quase-linear para dominadores em grafos de fluxo; definições de `idom`, semi-dominador | Estático, não incremental | Base dos algoritmos |
| Ramalingam & Reps (1994) | Manutenção incremental do dominator tree para grafos redutíveis | Redutíveis; não cobre DAG temporal genérico | Base do incremental |
| Georgiadis et al. (2016) | Estudo experimental de dominadores dinâmicos; algoritmos e comparação | Estático; não temporal | Implementação e benchmark |
| Kempe, Kleinberg & Kumar (2000) | Alcançabilidade time-respecting; problemas de conectividade e inferência em redes temporais | Não trata expressividade de GNNs | Definição de caminho temporal |
| Holme & Saramäki (2012) | Survey de redes temporais; modelos e métricas | Não trata biconectividade | Contexto e vocabulário |
| Buß et al. (2020) | Aspectos algorítmicos de temporal betweenness; centralidade temporal | Betweenness ≠ corte; não é dominador | Baseline de interpretabilidade |
| Souza et al. (2022) | Temporal-WL; MP-TGN vs WA-TGN; PINT | Não trata biconectividade nem distância global | Baseline e alvo da impossibilidade |
| Rossi et al. (2020) | TGN; memória e codificação temporal | Message passing local | Baseline e infraestrutura |
| Xu et al. (2020) | TGAT; atenção temporal e codificação funcional | Local | Baseline |
| Ying et al. (2021) | Graphormer; atenção com codificação estrutural | Distância estática | Base da arquitetura |
| Beddar-Wiesing et al. (2024) | WL para grafos dinâmicos atribuídos | Snapshots; sem biconectividade/distância | Related work |

### 2.1 O que esses trabalhos **não** respondem

- Qual é a definição de vértice de corte temporal que se reduz ao estático?
- O temporal-WL identifica dominadores? (Souza et al. não testam.)
- Como computar dominadores de grupo para atores?
- Como manter a estrutura sob janela deslizante?
- Existe block-cut tree temporal?
- Qual o limite superior de expressividade (2-FWL temporal)?

Essas são as lacunas que o projeto ocupa.

---

## 3. Leitura complementar (a fazer)

| Tema | Referência sugerida | Por que ler |
|---|---|---|
| Grafos temporais (survey) | Michail, *An Introduction to Temporal Graphs* | Vocabulário e modelos |
| Conectividade temporal | Akrida et al. (temporal connectivity/vertex connectivity) | Definir “componente” e “2-conectividade” |
| Algoritmos temporais | Mertzios et al. | Complexidade de problemas temporais |
| Strong articulation points | Italiano, Laura & Santaroni (2010) | Articulações em grafos dirigidos; possível adaptação |
| Dominadores simples | Cooper, Harvey & Kennedy (2001) | Algoritmo de dominadores para DAG/CFG |
| Dynamic dominators | Georgiadis et al. (2016) e trabalhos citados | Incremental |
| 2-vertex-connected digraphs | Italiano et al. | Block decomposition dirigida |
| Temporal Menger | literatura de conectividade temporal | 2-conectividade temporal |
| TGB | Huang et al. / Yu et al. (2023) | Benchmarks e baselines recentes |
| DyGFormer | Yu et al. (2023) | Baseline forte |
| GraphMixer | Cong et al. (2023) | Baseline simples e forte |
| Temporal betweenness | Buß et al. (2020) e extensões | Interpretabilidade |
| Expressividade de TGNs | Souza et al. (2022) e respostas | Estado da arte |

**Regra:** não citar uma referência que não foi lida. Para as ainda não lidas,
usar “a verificar” e não atribuir números.

---

## 4. Tabela de lacunas

| Referência | Cortes temporais | Dominadores | Incremental | Expressividade | Block-cut temporal | Real |
|---|---|---|---|---|---|---|
| Zhang et al. (2023) | estático | estático | não | estático | estático | ZINC |
| Brandão & Santos | proposta | proposta | proposta | hipótese | não | proposto |
| Souza et al. (2022) | não | não | não | temporal | não | synthetic |
| Rossi et al. (2020) | não | não | memória | local | não | Wikipedia/Reddit/etc. |
| Buß et al. (2020) | betweenness | não | não | não | não | não |
| Lengauer & Tarjan (1979) | não | sim | não | não | não | não |
| Ramalingam & Reps (1994) | não | sim | sim | não | não | não |

A tabela é o mapa do projeto: as colunas vazias são as contribuições.

---

## 5. Gestão bibliográfica

- `references.bib` no repositório; chaves `autorAnoPalavra` (por exemplo,
  `zhang2023biconnectivity`).
- Zotero com pastas: `fundamentos`, `temporal`, `expressividade`, `algoritmos`,
  `dados`.
- PDFs em `references/` com nome `autorAno_titulo.pdf`; não versionar a pasta
  inteira se crescer além de ~20 MB.
- Toda citação no texto tem entrada no `.bib`; toda entrada tem nota de leitura
  aqui.
- Revisar a bibliografia a cada artigo; não deixar para o fim.

### Exemplo de entrada

```bibtex
@inproceedings{zhang2023biconnectivity,
  title     = {Rethinking the Expressive Power of {GNN}s via Graph Biconnectivity},
  author    = {Zhang, Bohang and Luo, Shengjie and Wang, Liwei and He, Di},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023},
  url       = {https://arxiv.org/abs/2301.09505}
}
```

---

## 6. Próximas leituras (ordem)

1. Souza et al. (2022) — indispensável para a impossibilidade.
2. Kempe, Kleinberg & Kumar (2000) — definição de alcançabilidade.
3. Lengauer & Tarjan (1979) — dominadores.
4. Ramalingam & Reps (1994) — incremental.
5. Buß et al. (2020) — betweenness e interpretabilidade.
6. Italiano et al. (2010) — articulações dirigidas.
7. Michail — survey de grafos temporais.
8. TGB/DyGFormer/GraphMixer — baselines recentes.
