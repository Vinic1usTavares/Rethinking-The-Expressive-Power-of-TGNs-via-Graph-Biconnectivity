# 00 — Plano geral do projeto

**Projeto:** Gargalos Temporais em Temporal Graph Networks — generalização da
biconectividade para grafos temporais.

**Horizonte:** projeto de disciplina de mestrado, com entregáveis encadeados em
poucas fases. O plano descreve o núcleo exigido pela disciplina e, separadamente,
as extensões que dariam um artigo ou uma continuação de pesquisa. Não há
calendário fixo neste documento; as datas ficam fora do repositório.

**Status:** plano inicial, 2026-11-19. Memo de definições na versão 0.1; oráculo
de força bruta e exemplos R1–R10 verificados por código. Dominadores e cortes
rápidos são o próximo work package.

---

## 0. Resumo executivo

A literatura estática recente mostrou que a maioria das GNNs — inclusive
arquiteturas expressivas como GSN e CWN — não resolve problemas elementares de
biconectividade, porque a agregação local não vê distância global (Zhang et al.,
2023). A solução conhecida, GD-WL/Graphormer-GD, injeta distâncias
(*shortest-path* e *resistance*) na atenção e recupera a expressividade com custo
`Θ(n²)` por camada.

Este projeto pergunta se o fenômeno se repete no regime temporal. Em TGNs, a
alcançabilidade é **assimétrica** e dependente de tempo: um caminho
*time-respecting* de `u` para `v` não implica o inverso. Logo, “vértice de corte”
de Tarjan não se transfere diretamente. A hipótese central é que a generalização
correta passa por **dominadores** sobre o DAG de expansão temporal, com uma noção
de corte relativa a uma fonte e a uma janela, agregada sobre fontes de interesse.

O projeto tem quatro pilares, em ordem de prioridade:

1. **Fundação (núcleo):** definir biconectividade temporal em três
   granularidades (evento, ator, transição), provar a redução ao caso estático e
   caracterizar o que se perde quando se tenta uma definição única.
2. **Algoritmos (núcleo):** implementar o oráculo de remoção e a versão por
   dominadores, comparar os dois e medir complexidade.
3. **Impossibilidade (extensão):** construir contraexemplos temporais que
   mostrem que o temporal-WL — e, portanto, MP-TGN, WA-TGN e PINT — não
   identifica esses cortes.
4. **Método e validação (extensão):** definir Temporal GD-WL, implementá-lo como
   Temporal GD-Attention e medir detecção em tarefas sintéticas.

O projeto não é “mais uma camada de atenção”. É a construção de um **quadro
definicional e algorítmico** para biconectividade temporal; a arquitetura, se
couber no prazo, é prova de conceito, não requisito de conclusão.

---

## 1. Problema e motivação

TGNs (Rossi et al., 2020; Xu et al., 2020) são o padrão para grafos dinâmicos
representados como streams de eventos. A maioria é *message passing* local: cada
evento atualiza a memória do nó com informação da vizinhança recente. Souza et
al. (2022) formalizam um teste WL temporal e mostram que MP-TGN e WA-TGN têm
poderes incomparáveis; PINT combina *message passing* injetivo com features
posicionais relativas, mas não incorpora distância global de alcançabilidade nem
dominância.

Paralelamente, Zhang et al. (2023) provam que a limitação do 1-WL estático é
real para biconectividade: MPNNs, GSN, CWN e a maioria das arquiteturas revisadas
não distinguem sequer grafos com e sem vértice/aresta de corte. A solução
GD-WL/Graphormer-GD injeta distâncias na atenção e resolve todos os problemas de
biconectividade com custo `Θ(n²)` por camada.

A lacuna temporal é tripla:

1. Não há definição formal de vértice/aresta de corte para grafos temporais
   compatível com a assimetria da alcançabilidade.
2. Não há prova de que TGNs existentes não identificam esses cortes.
3. Não há arquitetura que injete distância/dominância de forma
   incrementalmente atualizável.

**Relevância prática.** Em detecção de fraude, um “ator-ponte” que intermedeia
dois clusters temporalmente desconectados é o gargalo que se quer encontrar. Em
epidemiologia de contatos e difusão de informação, o nó que serve de único elo
temporal entre comunidades é o alvo natural de intervenção. Em redes de
transporte e logística, o evento que quebra a cadeia temporal é o ponto de
falha.

---

## 2. Pergunta de pesquisa e hipóteses

**Pergunta central:** como generalizar biconectividade para grafos temporais de
modo que a definição (i) se reduza ao caso estático, (ii) respeite a assimetria
fonte/destino, (iii) seja computável de forma exata e incremental e (iv) seja
apreensível por uma TGN com atenção informada por distância/dominância?

| ID | Hipótese | Como falsificar |
|---|---|---|
| H1 | Existe uma noção de corte por remoção, agregada sobre fontes, que coincide com vértices de corte estáticos no limite estático | Contraexemplo de grafo estático cujo corte não é recuperado, ou corte temporal espúrio |
| H2 | O temporal-WL não distingue pares de grafos temporais que diferem apenas no status de dominância | Encontrar um par indistinguível pelo WL que o WL separe, ou provar que o WL codifica dominância |
| H3 | Features de dominância estritamente aumentam a expressividade sobre distância de chegada mais cedo | Ablação: remover dominância não piora nenhuma tarefa difícil |
| H4 | Temporal GD-Attention é tão expressiva quanto Temporal GD-WL com a mesma matriz de distância/dominância | Contraexemplo de separação que o WL separa e a atenção não |
| H5 | A manutenção incremental é viável: custo amortizado subquadrático por evento e speedup ≥ 5× sobre recomputação | Medição de tempo/memória em streams crescentes |
| H6 | O ganho em tarefas sintéticas se transfere para predição de links, sobretudo em arestas tipo ponte | Nenhum ganho significativo na estratificação por ponte, ou regressão nos benchmarks |

H1–H4 são teóricas; H5–H6 são empíricas e ficam como extensão. O núcleo do
projeto se sustenta com H1–H2 e a verificação por código; H3–H6 são metas de
continuidade, não condições de conclusão. Ver plano B em
`07_riscos_e_cronograma.md`.

---

## 3. Contribuições esperadas

| ID | Contribuição | Tipo | Papel no projeto |
|---|---|---|---|
| C1 | Quadro de definições de biconectividade temporal em três granularidades, com desiderata e teoremas de equivalência | Teórica | núcleo — memo |
| C2 | Teorema de redução ao caso estático (nível de ator) e contraexemplo de que o nível de evento não reduz | Teórica | núcleo — memo |
| C3 | Contraexemplos temporais e teorema de impossibilidade para temporal-WL/MP-TGN/WA-TGN/PINT | Teórica | extensão |
| C4 | Temporal GD-WL e Temporal GD-Attention, com teorema de expressividade e análise de custo | Teórica/metodológica | extensão |
| C5 | Algoritmos exatos e incrementais para dominadores temporais e articulation points de alcançabilidade, com análise de complexidade | Algorítmica | núcleo — oráculo + dominadores |
| C6 | Benchmark sintético com ground truth exato, protocolo experimental e biblioteca open-source | Empírica/artefato | núcleo mínimo |

A contribuição científica mais original é, provavelmente, **C1+C2**: mostrar que
a generalização “óbvia” (um evento que domina outro) não recupera o caso
estático, e que a noção fiel é um **corte de grupo no nível de ator**. Isso
reorganiza o problema e evita que a literatura adote uma definição que não
generaliza. C3–C4 e C6 completo são extensões; o projeto de disciplina entrega
C1, C2 e a parte de C5 necessária para verificar os rótulos.

---

## 4. Escopo e não-escopo

**Dentro do escopo:**

- Streams de eventos com timestamp, tempo discreto ou contínuo, sem atributos
  obrigatórios.
- Alcançabilidade time-respecting com espera máxima `Δ` e janela `[t0,t1]`.
- Cortes de evento, de ator e de transição; versões fonte-relativas e globais.
- Dominadores em DAGs e manutenção incremental sob inserção.
- Expressividade: temporal-WL, GD-WL, atenção tipo Transformer.
- Predição de links e detecção de gargalos em dados sintéticos e reais.
- Interpretabilidade estrutural (XAI): certificados de criticidade.

**Fora do escopo (ou extensões):**

- Modelos epidemiológicos contínuos e inferência causal.
- Grafos temporais com pesos contínuos, hipergrafos e grafos temporais
  atribuídos em alta dimensionalidade (mencionados como trabalho futuro).
- Aprendizado generativo de grafos temporais.
- Prova de que existe uma única definição “correta” de biconectividade temporal.
  O projeto defende uma **família** de definições com teoremas de relação, não
  uma definição dogmática.
- Otimização de arquiteturas para SOTA em benchmarks; o foco é expressividade
  estrutural e validade científica.

---

## 5. Princípios metodológicos

1. **Definição antes de arquitetura.** Nenhuma rede é treinada antes de as
   definições e os rótulos exatos estarem fechados.
2. **Ground truth exato em grafos pequenos.** Em grafos grandes, aproximação só
   com limite de erro ou com validação em subgrafos.
3. **Separar expressividade de aprendizado.** Um modelo pode ser expressivo e
   não treinar; o projeto mede as duas coisas separadamente, e só se a extensão
   couber no prazo.
4. **Splits causais.** Eventos de validação/teste estritamente posteriores aos de
   treino; sem vazamento de futuro.
5. **Múltiplas seeds e intervalos de confiança.** Nada de “melhor run”.
6. **Eficiência é resultado de primeira classe.** Tempo por evento, memória e
   speedup entram nas tabelas, não no apêndice.
7. **Reprodutibilidade.** Config, seed, hash de dados e comando em todo
   resultado.
8. **Resultado negativo é resultado.** Se o ganho real não aparecer, o projeto
   reporta e explica, em vez de esconder.

---

## 6. Fases do projeto

| Fase | Entrega principal | Depende de |
|---|---|---|
| F0 — Fundação e literatura | Mapa de lacunas, auditoria de definições, ambiente e oráculo de força bruta | — |
| F1 — Formalização | `docs/definitions.md`, T1–T6, exemplos R1–R10 | F0 |
| F2 — Algoritmos | Dominadores exatos, cortes de evento/transição, comparação com oráculo | F1 |
| F3 — Cortes de ator | Oráculo exato em grafos pequenos, bitsets, multiplicidade `κ` | F2 |
| F4 — Extensão | Contraexemplo de temporal-WL, Temporal GD-Attention ou estudo de caso | F3 |

**Regra de ouro:** F1 e F2 não são pré-requisitos burocráticos. Se eles
atrasarem, o restante atrasa; se forem malfeitos, os experimentos medem a coisa
errada. F4 é opcional: o projeto pode ser concluído sem ela.

---

## 7. Gates go/no-go

| Gate | Critério de passagem | Se falhar |
|---|---|---|
| G0 — Fundação | Definições candidatas escritas; literatura mapeada; oráculo validado em 100 grafos pequenos | Reduzir para memo de definições + oráculo |
| G1 — Formalização | T1 e T2 provados; T3/T4 com prova ou contraexemplo; revisão do orientador | Pivotar para “família de noções” sem teorema de redução forte |
| G2 — Algoritmos | Cortes de evento e transição corretos contra o oráculo; cortes de ator exatos em `N ≤ 10³` | Reportar aproximação conservadora e caracterizar a dificuldade |
| G3 — Extensão | Um contraexemplo reproduzível ou um experimento sintético com resultado | Cortar a extensão; entregar núcleo + limitações |

---

## 8. Ordem de execução

| Ordem | Foco | Marco |
|---|---|---|
| 1 | Definições, notação, `D_ev`, T1–T6 | G1 |
| 2 | Oráculo de remoção e rótulos R1–R10 | G2 |
| 3 | Dominadores, cortes de evento/transição, comparação | G2 |
| 4 | Cortes de ator exatos e `κ` | G2 |
| 5 | Extensão: temporal-WL ou atenção | G3 |
| 6 | Relatório, pacote de reprodutibilidade, apresentação | — |

**Folga:** não há buffers de meses. A folga é de escopo: F4 pode ser cortada sem
comprometer o núcleo.

---

## 9. Entregáveis

- **Memo de definições** (`docs/definitions.md`), com exemplos e não-exemplos.
- **Oráculo** de alcançabilidade e remoção, em Python puro, com rótulos JSON.
- **Biblioteca mínima** `tgbiconn`: `EventStream`, `D_ev`, alcançabilidade,
  dominadores e cortes.
- **Benchmark sintético** pequeno, com famílias e ground truth exato.
- **Relatório final** curto: teoria, algoritmos, resultados e limitações.
- **Pacote de reprodutibilidade:** ambiente, seeds, resultados JSON e comando.
- **Artigo ou nota técnica** apenas se o núcleo estiver fechado; não é requisito
  da disciplina.
- **Material de apresentação:** slides e uma figura por resultado principal.

---

## 10. Métricas de sucesso

| Dimensão | Métrica | Meta |
|---|---|---|
| Teoria | Definições e teoremas centrais | A1–A4, B1–B2, T1–T6 com prova ou contraexemplo |
| Algoritmos | Correção | 100% de concordância com oráculo em 100 grafos pequenos |
| Algoritmos | Eficiência | custo `O(N+M)` por fonte; memória `O(N+M)` |
| Synthetic | Detecção de corte | ≥ 95% de acurácia graph-level no conjunto difícil; baseline ≤ 80% (extensão) |
| Reprodutibilidade | Pacote | um comando reproduz os rótulos principais em CPU |

---

## 11. Relação com a disciplina (Self Attention — LLMs — VFM)

A proposta-semente conecta o projeto a dois eixos da disciplina:

- **Self-attention / LLMs / VFM:** a solução é um mecanismo de atenção tipo
  Transformer com codificação estrutural, na linha de Graphormer. A pergunta
  “o que a atenção precisa ver para ser expressiva?” é central.
- **Explainable AI:** um gargalo temporal é uma explicação estrutural
  interpretável para por que certos eventos são críticos ao fluxo de informação.
  O certificado `(s,w,v)` — “todo caminho de `s` a `w` passa por `v`” — é uma
  explicação auditável, não uma importância aprendida opaca.

O plano do projeto mantém essa conexão, mas não se limita a ela: a contribuição
principal é a fundação definicional e algorítmica.

---

## 12. Anti-patterns

- Chamar algo de “vértice de corte temporal” sem provar a redução ao caso
  estático.
- Testar só em dados reais, onde não há ground truth de corte.
- Comparar apenas com GCN/GAT e não com PINT.
- Usar eventos futuros na construção de features.
- Reportar “100%” em synthetic sem um conjunto difícil e sem controle de
  vazamento.
- Medir speedup sem verificar que a saída incremental é idêntica à recomputação.
- Confundir betweenness temporal (contagem de caminhos) com dominância (todos os
  caminhos).
- Adotar uma definição porque é computacionalmente conveniente, sem mostrar o
  que ela perde.

---

## 13. Riscos de alto nível

| ID | Risco | Plano B |
|---|---|---|
| R1 | A definição por evento não reduz ao caso estático | Adotar corte de grupo no nível de ator como definição primária (já previsto em C1) |
| R2 | O temporal-WL se mostra forte demais e separa os contraexemplos | Pivotar para “PINT + distância” e para um resultado de expressividade relativa, não de impossibilidade absoluta |
| R3 | Cálculo all-sources é caro demais | Amostrar fontes, usar bitsets para grafos médios e aproximação com limite de erro |
| R4 | Deleção em janela deslizante é difícil | Recomputação periódica por épocas + rollback; medir o custo e declarar a limitação |
| R5 | Nenhum ganho em dados reais | Publicar teoria + synthetic + estudo de caso; analisar a negativa |
| R6 | Sem GPU local | CPU para desenvolvimento; GPU em nuvem para campanhas; reduzir modelos |
| R7 | Vazamento temporal ou bug silencioso | Testes de propriedade, oráculo independente, revisão de código, auditoria de splits |

Detalhes, gatilhos e contingência em `07_riscos_e_cronograma.md`.

---

## 14. Próximos passos

- [x] Escrever `docs/definitions.md` com as definições, T1–T6 e R1–R10.
- [x] Implementar o oráculo de alcançabilidade e remoção (Python puro).
- [x] Rodar R1–R10 e comparar os rótulos com o memo
      (`results/metrics/examples_R1_R10.json`).
- [x] Implementar o DAG completo `D_ev^s` e os dominadores de uma fonte;
      comparar cortes de evento/transição com o oráculo.
- [x] Implementar cortes de ator exatos e a aproximação conservadora
      (`tgbiconn/biconnectivity.py`); falta o benchmark de escala.
- [ ] Baixar Souza et al. (2022) e colocá-lo em `references/`, se a extensão de
      expressividade for retomada.
- [ ] Ler Zhang et al. (2023) com fichamento em `06_bibliografia_comentada.md`.
- [ ] Criar ambiente Python 3.11/3.12 com PyTorch CPU (só na extensão).
- [ ] Escrever o relatório final a partir dos resultados reproduzíveis.
