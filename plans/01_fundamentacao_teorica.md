# 01 — Fundamentação teórica

**Objetivo:** fixar o vocabulário e as definições de biconectividade temporal,
provar o que se reduz ao caso estático, isolar o que é genuinamente temporal e
deixar explícitas as obrigações de prova antes de qualquer arquitetura.

**Status:** proposta inicial. Nenhum teorema provado; nenhum contraexemplo
verificado por código. Este documento é um *backlog de prova*, não um resultado.

---

## 0. Por que uma fundação própria

Zhang et al. (2023) definem biconectividade em grafos **não-dirigidos** e usam
três noções equivalentes: remoção de vértice (aumenta componentes), certificado
por pares (todo caminho entre `a` e `b` passa por `v`) e árvore de blocos. Em
grafos temporais, a alcançabilidade é **dirigida** e **dependente de tempo**.
As três noções deixam de ser equivalentes, e a tentativa de importar Tarjan
produz definições que não se reduzem ao caso estático.

O objetivo desta parte é construir uma **família de definições** com teoremas de
relação, em vez de escolher uma definição por conveniência. O projeto defende que
essa é a generalização cientificamente honesta: não existe uma única noção que
satisfaça todos os desiderata, mas existe uma noção canônica para cada
granularidade.

---

## 1. Notação e objetos

Um **grafo temporal** é uma tripla `G = (V, E, τ)`, com:

- `V` conjunto de atores;
- `E = {e_1, ..., e_N}` conjunto de eventos `e = (u, v, t, x_e)`, com
  `u, v ∈ V`, `u ≠ v`, `t ∈ R` e atributos `x_e ∈ R^d` opcionais;
- `τ: E → R` a projeção temporal, com eventos ordenados por tempo (empates
  desfeitos por um id determinístico).

Um **caminho time-respecting** é uma sequência `P = (e_1, ..., e_k)` tal que
`head(e_i) = tail(e_{i+1})` e `0 ≤ t_{i+1} − t_i ≤ Δ`, onde `Δ ∈ [0, ∞]` é a
**espera máxima** permitida. O caminho está **dentro da janela**
`W = [t_0, t_1]` se `t_0 ≤ t_i ≤ t_1` para todo `i`.

Escrevemos `u ⇝_{W}^{Δ} v` se existe um caminho time-respecting dentro de `W`
que começa em um evento com cauda `u` e termina em um evento com cabeça `v`.
A relação de alcançabilidade é

```
R_W^Δ(G) = { (u,v) ∈ V × V : u ⇝_{W}^{Δ} v }.
```

Por convenção, `R` é reflexiva (caminho vazio) e consideramos apenas pares
**não triviais** `u ≠ v` ao definir cortes. `R` **não é simétrica**:
`u ⇝ v` não implica `v ⇝ u`. Ela também **não é transitiva** em geral: os
caminhos testemunha de `u ⇝ v` e `v ⇝ w` podem não ser concatenáveis no tempo,
porque o segundo pode começar antes de o primeiro chegar. O contraexemplo é
`docs/definitions.md`, R10. Transitividade vale apenas em regimes degenerados,
como o de T1 (todas as arestas em todos os tempos).

**Remoções.** `G − e` remove o evento `e`; `G − v` remove todos os eventos
incidentes ao ator `v` (tanto como cauda quanto como cabeça); `G − a` remove uma
transição `a` do DAG de expansão (definida abaixo). A remoção de um ator não é a
mesma coisa que a remoção de um evento: é um **corte de grupo**, porque um ator
aparece em vários eventos.

**DAG de expansão temporal.** Há três construções úteis; o projeto precisa fixar
uma canônica e provar as equivalências.

1. **DAG de eventos** `D_ev`: um nó por evento; arco `e_i → e_j` se
   `head(e_i) = tail(e_j)` e `0 ≤ t_j − t_i ≤ Δ`; super-fonte `s` ligada aos
   eventos de partida e super-sorvedouro `w` ligado aos eventos de chegada.
   É o mais compacto e suficiente para alcançabilidade.
2. **DAG de estados** `D_st`: um nó `(v,t)` por estado ator-tempo; arestas de
   espera `(v,t) → (v,t')` para `t < t'` e arestas de evento
   `(u,t_e^-) → (v,t_e)`; super-fonte e super-sorvedouro.
3. **DAG evento-estado** `D_es`: nós de evento e nós de estado, com arcos
   `estado(u,t) → evento(e)` (partida), `evento(e) → estado(v,t)` (chegada) e
   `estado(v,t) → estado(v,t')` (espera). É o mais fiel, mas o maior.

**Decisão D9 (adotada):** `D_ev` é canônico para alcançabilidade e cortes. `D_es`
fica para quando a semântica de espera/estado for necessária; a equivalência de
alcançabilidade entre os dois é uma obrigação separada, não uma hipótese
implícita. Em `D_ev`, um evento é um nó, um ator é o conjunto `S_v` e uma
transição é um arco; cortes de transição se calculam por node-splitting no
próprio `D_ev` (memo, T4).

---

## 2. Por que a transferência direta falha

1. **Assimetria.** Em grafo não-dirigido, `u ~ v` é simétrico; em temporal,
   `u ⇝ v` não implica `v ⇝ u`. Um “vértice de corte” que separa `u` de `v` pode
   não separar `v` de `u`.
2. **Sem componentes conexas não-dirigidas.** O DAG de expansão é acíclico; suas
   componentes fortemente conexas são triviais. “Aumentar o número de
   componentes” não é a definição certa.
3. **Tempo importa.** Dois grafos com o mesmo grafo subjacente e os mesmos
   eventos, mas ordenações temporais diferentes, podem ter cortes diferentes.
4. **A janela importa.** Um evento pode ser gargalo em `W_1` e deixar de ser em
   `W_2`, porque um novo caminho alternativo apareceu. O conjunto de cortes não
   é monotônico sob crescimento da janela.
5. **Multiplicidade.** O mesmo par de atores pode interagir várias vezes; colapsar
   em uma aresta estática perde a informação de qual evento é crítico.
6. **Espera.** `Δ = 0` e `Δ = ∞` produzem noções diferentes; a escolha de `Δ`
   é parte da definição, não um detalhe de implementação.

---

## 3. Desiderata

| ID | Desideratum | Significado operacional |
|---|---|---|
| D1 | Redução ao estático | No limite estático, a noção de ator coincide com vértice de corte |
| D2 | Assimetria | A definição distingue fonte e destino; não força simetria artificial |
| D3 | Invariância temporal | Deslocar todos os tempos e renomear atores não muda o resultado |
| D4 | Localidade por janela | O corte é relativo a `W`; a definição compõe janelas |
| D5 | Decomposição | Produz uma estrutura tipo block-cut tree ou uma hierarquia justificada |
| D6 | Tratabilidade | Custo polinomial; idealmente near-linear por snapshot e incremental |
| D7 | Expressividade | Não é capturada pelo temporal-WL local |
| D8 | Aprendibilidade | Pode ser injetada como feature/atenção sem quebrar a invariância |
| D9 | Estabilidade | Pequenas perturbações de timestamp não mudam o resultado com frequência |
| D10 | Interpretabilidade | Todo corte tem um certificado auditável `(s,w,v)` |

Nenhuma definição satisfaz todos os desiderata de forma trivial. O teorema de
impossibilidade de uma definição única é, ele mesmo, um possível resultado da
projeto (ver §9).

---

## 4. Definições candidatas

### 4.1 Corte de ator (primária)

**Definição A1 (corte de ator por remoção).** Um ator `v ∈ V` é um **corte
temporal de ator** em `G` relativo a `W` se existem `s, w ∈ V \ {v}`, `s ≠ w`,
tais que

```
s ⇝_{W}^{Δ} w   em G,   mas   s ⇝_{W}^{Δ} w   não vale em G − v.
```

Isto é o análogo direto de “remover `v` aumenta o número de componentes” no caso
estático, restrito a pares que não envolvem `v` (para evitar trivialidade).

**Definição A2 (certificado por par).** `v` é corte de ator para o par `(s,w)` se
`v ∉ {s,w}`, `s ⇝ w` em `G`, e **todo** caminho time-respecting de `s` a `w` em
`W` passa por algum evento incidente a `v`.

**Proposição (T2, provada no memo §3.2).** A1 ⇔ A2, para `W` e `Δ` fixos. A prova é direta:
se todo caminho passa por `v`, remover `v` destrói a alcançabilidade; se remover
`v` destrói, então não há caminho evitando `v`.

**Definição A3 (dominador de grupo).** Seja `S_v` o conjunto de nós de evento
incidentes a `v` em `D`. Dizemos que `S_v` **domina** `w` a partir de `s` se todo
caminho de `s` a `w` em `D` contém ao menos um nó de `S_v`. Então `v` é corte de
ator sse existe `(s,w)` tal que `S_v` domina `w` a partir de `s`.

A3 é a caracterização computacional. O ponto crucial: **não é um dominador
simples**, é um dominador de **conjunto**. A tentativa de contrair todas as
ocorrências de `v` em um único nó falha, porque cria ciclos (ver T6).

### 4.2 Corte de evento (análogo a aresta)

**Definição B1 (corte de evento).** Um evento `e ∈ E` é um **corte temporal de
evento** em `W` se existem `s, w ∈ V` com `s ⇝ w` em `G` e `s ⇝ w` falso em
`G − e`.

Semanticamente, um evento é uma interação; B1 é o análogo temporal de uma
**aresta de corte** (ponte), não de um vértice de corte. Em `D_ev`, `e` é um nó;
B1 é um dominador de nó simples: `e` domina `w` a partir de `s`.

**Definição B2 (corte de transição).** Seja `a` um arco de `D_ev` (por exemplo,
a transição entre dois eventos consecutivos de um ator). `a` é um **corte de
transição** se existem `s,w` tais que todo caminho de `s` a `w` usa `a`. Em
grafos dirigidos, é a noção de **ponte** (bridge) de `D_ev`; pode ser calculada
por dominadores de aresta ou por node-splitting.

B1 e B2 não são a mesma coisa: remover um evento remove um nó e todos os arcos
incidentes; remover uma transição remove um arco. O plano é usar B2 como
ferramenta algorítmica e B1 como noção semântica.

### 4.3 Corte de ator versus corte de evento

O caso estático tem duas noções independentes: vértice de corte e aresta de
corte. O caso temporal herda essa separação:

- **Ator** ↔ vértice (remoção de todas as ocorrências);
- **Evento** ↔ aresta (remoção de uma interação);
- **Transição** ↔ aresta do DAG (ferramenta).

Não existe implicação geral “corte de evento ⇒ corte de ator” nem o inverso.
Exemplo: um único evento `u → v` é corte de evento (remove a única ligação), mas
nem `u` nem `v` são cortes de ator no sentido estático (remover `u` deixa `v`
isolado, mas o par `(u,v)` é excluído). Isso é exatamente o análogo de uma
ponte cujos extremos não são articulações.

### 4.4 Versões fonte-relativas e globais

- **Fonte-relativa:** `v` é corte para uma fonte `s` fixa se existe `w` tal que
  todo caminho `s → w` passa por `v`. É a noção mais natural para dominadores.
- **Existencial (global):** `v` é corte se existe **algum par** `(s,w)` separado.
  É a noção que se reduz ao estático (T1).
- **Universal por fonte (US):** para **toda** fonte `s`, existe um alvo `w_s`
  (possivelmente dependente de `s`) separado por `v`.
- **Universal por alvo (UT):** existe um alvo fixo `w` separado de **todas** as
  fontes. É a noção computável com uma super-fonte global, mas **não** é o mesmo
  que US, e não se reduz ao estático.

**Decisão D10:** a noção global primária é a **existencial**; US e UT são
métricas secundárias. A razão é T1: no grafo estático, um vértice de corte separa
*algum* par, não *todos* os pares nem *todas* as fontes de um alvo fixo.

### 4.5 Articulação forte (regime periódico)

Para grafos temporais periódicos/infinitos, o DAG de expansão quociente pode ser
fortemente conexo. Nesse regime, a noção de **strong articulation point**
(remoção desconecta a forte conectividade) é o análogo certo, e a literatura de
grafos dirigidos oferece algoritmos. Para janelas finitas, o DAG é acíclico e a
noção de alcançabilidade (A1) é a primária. O projeto deve tratar os dois regimes
separadamente; não misturar.

### 4.6 Betweenness temporal (baseline, não definição)

Buß et al. (2020) definem temporal betweenness como a fração de caminhos ótimos
que passam por um nó. É uma medida de **contagem de caminhos**, não de corte.
Todo corte de ator tem betweenness positiva para algum par, mas betweenness alta
não implica corte. A comparação entre as duas é um experimento de
interpretabilidade (E4), não uma equivalência.

---

## 5. Teoremas de redução e equivalência

### T1 — Redução ao estático (nível de ator)

**Enunciado.** Seja `G = (V, E_G)` um grafo não-dirigido conexo com `|V| ≥ 3`.
Construa `G★` com os mesmos atores e, para cada aresta `{u,v} ∈ E_G`, eventos
`(u,v,t)` e `(v,u,t)` para todo `t ∈ R` (ou em uma grade temporal
suficientemente fina), com `Δ = ∞` e `W` cobrindo todos os tempos. Então, para
todo `v ∈ V`:

```
v é vértice de corte de G   ⇔   v é corte temporal de ator em G★.
```

**Prova (esboço).** (⇒) Qualquer caminho temporal em `G★` projeta-se em um
caminho de `G`, pois cada evento corresponde a uma aresta. Se `v` é vértice de
corte, existem `s,w` em componentes distintas de `G − v`; todo caminho de `s` a
`w` em `G` passa por `v`. Logo todo caminho temporal passa por um evento
incidente a `v`, e remover `v` destrói `s ⇝ w`. (⇐) Se `v` não é vértice de
corte, existe um caminho de `s` a `w` em `G − v`. Como todas as arestas estão
disponíveis em todos os tempos e `Δ = ∞`, percorra esse caminho na ordem,
esperando quando necessário; obtém-se um caminho temporal em `G★ − v`. Logo `v`
não é corte temporal. ∎

**Observação.** A prova depende de “todas as arestas em todos os tempos”. Com um
conjunto finito de timestamps, um caminho estático pode não ser realizável na
ordem temporal; a redução falha. Isso não é um defeito: é a diferença entre o
regime estático e o temporal. O teorema serve para ancorar a definição, não para
afirmar que todo grafo temporal é estático disfarçado.

### T2 — Equivalência A1 ⇔ A2 ⇔ A3

Direta. A1 e A2 são a mesma afirmação por contraposição; A3 é a reformulação de
A2 em termos de dominador de conjunto. A prova completa precisa cuidar de
caminhos que passam por `v` como fonte ou destino (excluídos) e de eventos
repetidos (multigrafo temporal).

### T3 — Corte de evento e o limite “fino”

**Enunciado (versão precisa).** Seja `G` estático e `G_thin` uma temporalização
“fina”: um evento por aresta, com timestamps escolhidos de modo que a ordem
temporal seja compatível com uma orientação acíclica de `G`. Então:

1. se `{u,v}` é ponte em `G`, o evento correspondente é corte de evento em
   `G_thin`, na direção do evento;
2. a recíproca falha: um evento pode ser corte sem que a aresta seja ponte;
3. a recíproca vale sob a condição explícita de que nenhum caminho alternativo
   em `G − {u,v}` seja realizável como caminho time-respecting.

**Status:** (1) e (2) provados ou verificáveis; (3) é a caracterização a fechar.
Contraexemplos são fáceis: o tempo pode invalidar o caminho alternativo e criar
um corte que o grafo estático não tem. O projeto deve enunciar a condição de (3)
sem “sse” vago. Ver `docs/definitions.md`, T3.

### T4 — Corte de transição = ponte do DAG

Em `D_ev`, um arco `a` é corte de transição sse `a` é uma ponte (toda caminho
`s → w` usa `a`) para algum par. A caracterização por dominadores de aresta é
padrão; a implementação pode usar node-splitting. A parte não trivial é mapear
`a` de volta para um evento/estado com significado temporal e provar que a
remoção de `a` corresponde a uma operação semântica (por exemplo, “perder a
conexão entre dois eventos consecutivos do mesmo ator”).

### T5 — Não monotonicidade da janela

**Enunciado.** Existem `G`, `W_1 ⊂ W_2`, `v` tais que `v` é corte de ator em
`W_1` e não é em `W_2`.

**Prova.** Em `W_1`, o único caminho `s → a → w` passa por `a`; em `W_2`, um
evento novo cria `s → b → w`, evitando `a`. ∎

**Consequência.** “Criticalidade” é uma propriedade temporal local, não um
atributo fixo do ator. O projeto deve definir **persistência** (por quanto tempo um
corte permanece corte) e **taxa de aparecimento/desaparecimento**. Isso alimenta
a métrica de interpretabilidade e o algoritmo incremental.

### T6 — Por que o corte de ator é um corte de grupo

**Enunciado (informal).** Não existe uma construção geral que contraia todas as
ocorrências de um ator em um único nó de um DAG, preservando a alcançabilidade
temporal e a aciclicidade.

**Prova (esboço).** Considere um ciclo temporal `v → a → b → v` com timestamps
crescentes. Contrair as ocorrências de `v` em um único nó cria o ciclo
`v → a → b → v`, que não existe no DAG original (o caminho temporal é acíclico
porque os tempos crescem). Qualquer contração que evite o ciclo precisa remover
alguma aresta, perdendo alcançabilidade. ∎

**Consequência.** O análogo temporal de vértice de corte é um **dominador de
conjunto**, não um dominador de nó. Isso justifica A3 e explica por que a
definição ingênua “um evento que domina outro” não recupera o caso estático.
É, provavelmente, a observação central do capítulo de definições.

---

## 6. Programa de impossibilidade

### 6.1 Auditoria do temporal-WL

Antes de provar qualquer impossibilidade, é preciso **reproduzir** o temporal-WL
de Souza et al. (2022) e verificar o que ele vê. O plano:

1. Baixar o artigo e o código oficial (ou reimplementar a partir da definição).
2. Implementar o teste em um subconjunto pequeno de grafos temporais.
3. Comparar com um oráculo de alcançabilidade/remoção.
4. Medir se o WL separa pares com e sem corte.

**Gate:** se o WL separar os pares, a hipótese H2 falha. Nesse caso, o projeto
pivota para “PINT + distância” e para um resultado de expressividade relativa
(ver `07_riscos_e_cronograma.md`, R2).

### 6.2 Famílias de contraexemplos

| ID | Construção | O que deve mostrar |
|---|---|---|
| C1 | `T-Hourglass` (dois clusters ligados por um ator/sequência única) × `T-Cycle` (dois caminhos alternativos) com o mesmo multiconjunto de vizinhanças temporais locais | WL não distingue; corte de ator distingue |
| C2 | Par da Figura 2(a) de Zhang et al., temporalizado com timestamps que preservam as cores locais | Análogo temporal do contraexemplo estático |
| C3 | Dois grafos com as mesmas distâncias de chegada mais cedo, mas dominância diferente | Distância sozinha não basta |
| C4 | Mesmo grafo subjacente e mesmos eventos, ordenação temporal diferente | O tempo, não só a topologia, importa |

A construção precisa ser **verificada por código**: calcular as cores do WL e os
rótulos de corte, e salvar um JSON com o par e o resultado. Um contraexemplo
“no papel” não conta.

**Status (2026-11-27):** C1 não é testável com os geradores atuais de S1/S2,
porque eles sempre diferem em `n` e `m`. O par verificado é o da Figura S4 de
Souza et al.: o WL não-dirigido colide e os rótulos globais de corte de ator
diferem (nenhum × todos). Isso refuta H2 na forma global, mas não na forma
relativa ao par consultado; a distinção está em `04`, §1.7.

### 6.3 Estratégia de prova

- Lema 1: o temporal-WL é local — a cor de um ator após `T` iterações depende
  apenas do seu **desdobramento temporal** de profundidade `T`.
- Lema 2: as duas construções têm desdobramentos isomorfos até `T`, para `T`
  maior que o número de iterações.
- Lema 3: elas diferem no status de corte.
- Teorema: o WL não identifica cortes temporais.
- Corolário: MP-TGN, WA-TGN e PINT, por serem no máximo tão expressivos quanto o
  WL, também falham (citando os resultados de Souza et al. para a relação entre
  cada arquitetura e o WL).

O ponto frágil é o Lema 1: depende da definição exata do WL (se ele agrega todo o
passado ou apenas uma janela; se usa tempos absolutos ou relativos). A auditoria
de 6.1 existe para não construir uma prova sobre uma definição imaginária.

---

## 7. Temporal GD-WL e Temporal GD-Attention

### 7.1 Matriz de distância/dominância

Para uma janela `W`, defina um **perfil temporal** `D_W(u,v)` com:

- `δ_W(u,v)`: tempo de chegada mais cedo de `u` a `v` (∞ se inalcançável);
- `λ_W(u,v)`: última partida de `u` que ainda chega a `v` dentro de `W`;
- `η_W(u,v)`: número mínimo de eventos em um caminho;
- `dom_W(u,v)`: indicador/score de que `u` domina `v` a partir de uma fonte de
  interesse (ou a profundidade relativa na árvore de dominadores);
- `idom_W(v)`: dominador imediato, quando aplicável.

`D_W` é **assimétrica** e dependente do tempo. Não é uma métrica clássica:
`δ` satisfaz uma desigualdade temporal (com espera), mas `dom` é uma relação
parcial, não uma distância. O perfil é um vetor, não um escalar.

### 7.2 Regra de atualização

```
χ^t(v) = hash( { (D_W(v,u), χ^{t-1}(u)) : u ∈ V_W } )
```

onde `V_W` é o conjunto de atores ativos na janela. Esta é a adaptação direta de
GD-WL (Zhang et al., Eq. 3) ao regime temporal. A diferença é que `D_W` muda a
cada evento; a agregação precisa ser recalculada ou atualizada incrementalmente.

### 7.3 Atenção

A camada é a adaptação de Zhang et al. (Eq. 5):

```
Y_h = φ_1(D_W) ⊙ softmax( X W_Q^h (X W_K^h)^T ) + φ_2(D_W) (X W_V^h)
```

com `X` incluindo o estado de memória da TGN no instante `t`, e `φ_1, φ_2`
funções elementares (possivelmente aprendidas) aplicadas a `D_W`. A atenção é
sobre os atores ativos na janela, não sobre todos os eventos históricos; isso
mantém o custo comparável ao de PINT.

### 7.4 Obrigações teóricas

- **Expressividade (T8):** Temporal GD-WL com `D_W` completo distingue todos os
  pares que diferem em corte de ator/evento. Prova: `D_W` contém a relação de
  dominância; a quantificação sobre `(s,w)` é expressa pela agregação. A parte
  não trivial é mostrar que a agregação de `T` iterações é suficiente, ou que a
  construção da matriz já codifica o certificado.
- **Simulação (T9):** Temporal GD-Attention com `φ_1, φ_2` adequadas e
  suficientemente muitas cabeças/camadas é tão expressiva quanto Temporal
  GD-WL. Adaptação de Zhang et al., Teorema 4.4.
- **Limite superior (T10):** Temporal GD-WL é limitado por uma versão temporal do
  2-FWL; conjectura-se que 2-FWL temporal é totalmente expressivo para cortes.
- **Custo (T12 + análise da atenção):** `O(|V_W|^2)` por camada; com atenção
  esparsa/landmarks, `O(|V_W| · k)` para `k` vizinhos/estruturas. O projeto deve
  medir o trade-off exatidão × escala.

**Cuidado circular:** não incluir o rótulo “é corte” como feature. `D_W` deve
conter apenas quantidades estruturais (distância, dominância, profundidade),
não o alvo supervisionado. Caso contrário, T8 é trivial e inútil.

---

## 8. Block-cut tree temporal

No caso estático, a block-cut tree liga componentes biconexas e vértices de
corte. No caso temporal, há três candidatos:

1. **B1 — árvore de dominadores como hierarquia de criticalidade.** É uma
   árvore, mas não é uma decomposição em componentes biconexas; é uma
   “criticality tree”. Útil como estrutura de features e interpretação.
2. **B2 — componentes 2-vertex-connected do DAG dirigido.** A literatura de
   grafos dirigidos tem decomposições e “strong articulation points”; adaptar ao
   DAG de expansão pode produzir uma árvore de blocos. É a rota teórica mais
   promissora, mas exige cuidado com a direção.
3. **B3 — 2-conectividade temporal semântica.** Duas trajetórias
   time-respecting vertex-disjoint entre `u` e `v` (com a ordem temporal
   adequada). É a noção mais fiel, mas o teorema de Menger temporal não é
   trivial e a decomposição pode não ser uma árvore.

**Decisão D11:** B1 é entregável; B2 é objetivo de pesquisa; B3 é *stretch goal*.
O projeto não deve apostar o núcleo em B3.

Perguntas abertas: a decomposição temporal é única? É uma árvore? Sob quais
condições (por exemplo, grafo temporal fortemente conectado, espera infinita,
janela completa)? Um contraexemplo de não-unicidade é, por si só, um resultado
publicável.

---

## 9. Problemas abertos

| ID | Problema | Por que importa |
|---|---|---|
| P1 | Existe uma definição única que satisfaça D1–D10? | Se não, o projeto defende uma família; é um resultado, não uma fraqueza |
| P2 | Como computar dominadores existenciais (all-sources) em DAGs? | É o gargalo algorítmico do corte de ator global |
| P3 | Como manter a estrutura sob deleção/janela deslizante? | Streaming real exige expiração |
| P4 | Existe block-cut tree temporal? | Estrutura teórica central; conecta com 2-conectividade |
| P5 | Qual o limite superior de expressividade (temporal 2-FWL)? | Fecha a análise de expressividade |
| P6 | Como aproximar com limite de erro para janelas grandes? | Escala |
| P7 | Quão estável é o corte sob ruído de timestamp? | Robustez e interpretabilidade |
| P8 | Corte de ator (grupo) é NP-difícil em algum regime? | Delimita o que é tratável |
| P9 | Eventos atribuídos/ponderados mudam a noção? | Extensão natural |
| P10 | Como definir cortes em tempo contínuo/infinito? | Generalização além de streams finitos |

---

## 10. Backlog de prova

| ID | Obrigação | Depende de | Status | Risco |
|---|---|---|---|---|
| T0 | Memo de definições com exemplos e não-exemplos | — | `[x]` | baixo |
| T1 | Redução ao estático (ator) | T0 | `[x]` | médio |
| T2 | A1 ⇔ A2 ⇔ A3 | T0 | `[x]` | baixo |
| T3 | Corte de evento no limite fino | T1 | `[x]` | alto |
| T4 | Corte de transição = ponte do DAG | T0 | `[x]` | baixo |
| T5 | Não monotonicidade da janela | T0 | `[x]` | baixo |
| T6 | Corte de ator é grupo (não contrai) | T0 | `[~]` | médio |
| T7 | Impossibilidade para temporal-WL | T5, auditoria | `[ ]` | alto |
| T8 | Expressividade de Temporal GD-WL | T1–T7 | `[ ]` | alto |
| T9 | Simulação pela atenção | T8 | `[ ]` | médio |
| T10 | Limite superior (2-FWL temporal) | T8 | `[ ]` | alto |
| T11 | Block-cut tree temporal | T6, P4 | `[ ]` | muito alto |
| T12 | Complexidade de dominadores existenciais | T2 | `[ ]` | alto |

Provas e esboços estão no memo §5. T1 é verificado por código na Etapa 2
(grafos estáticos aleatórios × `G★`); T6 continua esboço até a formalização da
contração.

---

## 11. Critérios de aceite desta fundação

- [x] Definições A1–A4, B1–B2 e as versões fonte-relativa/global estão escritas
      em um memo standalone, com pelo menos 3 exemplos e 3 não-exemplos cada
      (`docs/definitions.md`).
- [~] T1, T2, T4 e T6 provados (ou refutados com contraexemplo documentado);
      T6 ainda é esboço.
- [x] T3 e T5 caracterizados com condições explícitas, não só “conjectura”.
- [ ] Um script reproduzível verifica o contraexemplo de impossibilidade e
      imprime as cores do WL e os rótulos de corte.
- [ ] Tabela de auditoria: cada definição candidata comparada com Zhang et al.
      (2023), Souza et al. (2022), Buß et al. (2020) e a literatura de
      dominadores.
- [ ] Revisão do orientador registrada em `07_riscos_e_cronograma.md`.
