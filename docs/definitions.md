# Definições — Biconectividade temporal

**Status:** memo formal, versão 0.1 (2026-11-17). Este documento fixa as
definições usadas pelo projeto. Provas marcadas como *esboço* ainda não foram
verificadas por código; nada aqui deve ser citado como resultado fechado antes do
checklist do §10.

**Escopo.** Definir cortes de **ator**, **evento** e **transição** em streams de
eventos finitos, com janela $W$ e espera máxima $Δ$ explícitas; estabelecer as
relações com o caso estático e a hierarquia entre as três noções; dar algoritmos
de rotulagem e um formato de certificado. **Não** define block-cut tree temporal,
2-conectividade semântica nem arquitetura neural — esses itens estão listados no
§9.

**Documentos relacionados:** `plans/01_fundamentacao_teorica.md` (backlog
T0–T12), `plans/02_algoritmos_e_complexidade.md` (complexidade),
`plans/03_implementacao.md` (contratos de código).

---

## 0. Convenções

- $[D]$ definição, $[P]$ proposição com prova, $[E]$ exemplo, $[N]$ não-exemplo,
  $[?]$ em aberto.
- Toda noção é relativa a $(W, Δ)$. Não existe "corte temporal" absoluto: mudar a
  janela ou a espera muda o objeto.
- A noção global primária é a **existencial** (§3.7): existe *algum* par
  $(s,w)$ separado. As versões universal e fonte-relativa são reportadas
  separadamente.
- A remoção de ator é sempre um **corte de grupo** (§3.3 e T6). Não há contração
  de ator em um único nó.
- Números de exemplo ($R1$, $R2$, ...) são estáveis e usados nos testes.

---

## 1. Notação

### 1.1 Grafo temporal

Um **grafo temporal** é uma tripla $G = (V, E, τ)$:

- $V$ finito, os **atores**;
- $E = {e_1, ..., e_N}$, os **eventos** $e = (u, v, t, x_e)$, com $u, v ∈ V$,
  $u ≠ v$, $t ∈ R$ e atributos $x_e ∈ R^d$ opcionais;
- $τ(e) = t$ é a projeção temporal.

Convenções:

- eventos ordenados por $(t, id(e))$, com $id$ determinístico; escrevemos
  $e ≺ f$ para a ordem total $(τ(e), id(e)) < (τ(f), id(f))$. A ordem é estrita:
  eventos simultâneos são desempatados por $id$ e só podem ser encadeados nessa
  ordem;
- multigrafo temporal permitido: dois eventos podem ter o mesmo $(u,v,t)$;
  $id$ distingue;
- self-loops $u = v$ são excluídos (não são interações entre atores);
- $G|_W$ é o subgrafo induzido pelos eventos com $t ∈ W = [t_0, t_1]$.

### 1.2 Caminho time-respecting

Um **caminho** é uma sequência $P = (e_1, ..., e_k)$, $k ≥ 1$, tal que:

1. $head(e_i) = tail(e_{i+1})$ para $i < k$;
2. $e_i ≺ e_{i+1}$ para $i < k$ (a ordem total de §1.1);
3. $τ(e_{i+1}) − τ(e_i) ≤ Δ$;
4. $t_0 ≤ τ(e_i) ≤ t_1$ para todo $i$.

A condição 2 implica $τ(e_{i+1}) ≥ τ(e_i)$; a condição 3 é o limite de espera.
$Δ ∈ [0, ∞]$ é a **espera máxima**. $Δ = 0$ só permite transferências no mesmo
instante, e apenas na ordem de $id$; $Δ = ∞$ permite qualquer espera dentro de
$W$. O caminho começa em $tail(e_1)$ e termina em $head(e_k)$. O caminho vazio
existe apenas para a convenção reflexiva abaixo.

### 1.3 Alcançabilidade

$s ⇝_W^Δ w$ se existe caminho time-respecting em $G|_W$ de $s$ para $w$. A
relação é

$$
R_W^Δ(G) = { (s,w) ∈ V × V : s ⇝_W^Δ w }.
$$

Propriedades, todas relativas a $(W, Δ)$:

- **Reflexiva** por convenção ($s ⇝ s$ pelo caminho vazio).
- **Não simétrica** em geral: $s ⇝ w$ não implica $w ⇝ s$.
- **Não transitiva** em geral. Este ponto corrige uma suposição implícita dos
  planos e é fácil de esquecer: os caminhos testemunha de $u ⇝ v$ e $v ⇝ w$
  podem não ser concatenáveis no tempo, porque o segundo pode começar antes de o
  primeiro chegar. O contraexemplo é $R10$. Transitividade vale apenas em
  regimes degenerados, como o de T1 (todas as arestas disponíveis em todos os
  tempos).
- **Não monótona em $W$ para um par já alcançável**: se $s ⇝ w$ em $W$, crescer
  a janela só pode *destruir* cortes para esse par, porque acrescenta caminhos
  alternativos. Para o conjunto global de cortes, novos pares podem *criar*
  cortes (§5, T5).

### 1.4 Remoções

- $G − e$: remove o evento $e$.
- $G − v$: remove todos os eventos incidentes a $v$, como cauda **ou** cabeça.
- $G − a$: remove a transição $a$ (arco de $D_ev$), mantendo os eventos.
- $G − A$: remove um conjunto $A ⊆ E$ de eventos.

A remoção de um ator é um **corte de grupo**; a remoção de um evento, uma
interação; a remoção de uma transição, uma continuação no DAG. As três operações
têm significados diferentes e não devem ser confundidas.

### 1.5 Símbolos

| Símbolo | Significado |
|---|---|
| $V$, $E$, $N$ | atores, eventos, $N = \|E\|$ |
| $W = [t_0,t_1]$ | janela temporal |
| $Δ$ | espera máxima |
| $s ⇝_W^Δ w$ | alcançabilidade time-respecting |
| $S_v$ | eventos incidentes ao ator $v$ |
| $D_ev^s$ | DAG de eventos com raiz $r_s$ (§2.1) |
| $r_s$ | raiz artificial da fonte $s$ |
| $ω_w$ | sorvedouro artificial do alvo $w$ |
| $T_s$ | árvore de dominadores de $D_ev^s$ enraizada em $r_s$ |
| $idom_s(x)$ | dominador imediato de $x$ em $T_s$ |
| $κ_v(s,w)$ | multiplicidade do corte de ator (§3.4) |

---

## 2. DAG de expansão canônico

### 2.1 $D_ev^s$

Fixada uma fonte $s ∈ V$, o grafo $D_ev^s = (N_s, A_s)$ tem:

- nós $N_s = E ∪ {r_s} ∪ {ω_w : w ∈ V}$;
- arcos
  1. $r_s → e$ para todo $e$ com $tail(e) = s$;
  2. $e_i → e_j$ se $head(e_i) = tail(e_j)$, $e_i ≺ e_j$ e
     $τ(e_j) − τ(e_i) ≤ Δ$;
  3. $e → ω_w$ se $head(e) = w$.

Todos os eventos pertencem a $G|_W$. $r_s$ é a raiz; cada $ω_w$ é um
sorvedouro. $D_ev^s$ é acíclico porque todo arco não artificial avança na ordem
estrita $≺$; não há arcos entre eventos simultâneos em ambas as direções.

**Por que a raiz é por fonte.** Uma super-fonte global ligada a *todos* os
eventos mistura fontes diferentes e responde a uma pergunta universal, não
existencial. A distinção é a mesma de §3.7 e é uma fonte clássica de erro.

### 2.2 Lema 1 — correspondência de caminhos

$[P]$ Para todos $s, w ∈ V$ com $s ≠ w$,

$$
s ⇝_W^Δ w   ⇔   ω_w \text {é alcançável a partir de } r_s \text{ em } D_ev^s.
$$

**Prova.** Dado um caminho $e_1, ..., e_k$ de $s$ para $w$, os arcos
$r_s → e_1$, $e_i → e_{i+1}$ e $e_k → ω_w$ existem por construção. Reciprocamente,
um caminho $r_s → e_1 → ... → e_k → ω_w$ só usa arcos do tipo (2) entre eventos,
logo $e_1, ..., e_k$ satisfazem as condições de caminho time-respecting, com
$tail(e_1) = s$ e $head(e_k) = w$. ∎

**Caso $w = s$.** A convenção reflexiva $s ⇝ s$ não tem contrapartida em
$D_ev^s$: $ω_s$ só é alcançável se existir um ciclo temporal não vazio de $s$
para $s$. Como A1–A4 exigem $s ≠ w$, o lema é usado apenas nesse domínio.

### 2.3 Lema 2 — correspondência de remoções

$[P]$ Sob a correspondência do Lema 1:

| Operação em $G$ | Operação em $D_ev^s$ |
|---|---|
| $G − e$ | remover o nó $e$ |
| $G − v$ | remover o conjunto $S_v$ |
| $G − a$ | remover o arco $a$ |

**Prova.** Imediata: cada evento é um nó; um caminho usa um evento incidente a
$v$ sse usa um nó de $S_v$; uma transição é um arco. ∎

Este lema é o que permite tratar cortes de evento e de transição com
dominadores de nó e de arco. O corte de ator vira um **dominador de conjunto**,
não de nó.

### 2.4 Por que não contrair um ator

Se todos os nós de $S_v$ fossem contraídos em um único nó, um ciclo temporal
$v → a → b → v$ com tempos crescentes viraria o ciclo $v → a → b → v$ no DAG.
Isso mostra que a contração ingênua cria ciclos e alcançabilidade espúria. Uma
contração que preserve a aciclicidade precisa remover algum arco e perde
alcançabilidade. A formulação correta é de grupo (T6).

### 2.5 $D_es$

O DAG evento-estado $D_es$ (nós de evento e de estado $(v,t)$) não é canônico
neste memo. Ele é usado apenas quando a semântica de espera/estado for
necessária, e a equivalência de alcançabilidade com $D_ev$ fica como obrigação
separada. Para tudo neste documento, $D_ev^s$ basta.

---

## 3. Definições de corte

### 3.1 Corte de ator — A1

$[D]$ Um ator $v ∈ V$ é um **corte temporal de ator** em $G$ relativo a
$(W, Δ)$ se existem $s, w ∈ V \ {v}$, $s ≠ w$, tais que

$$
s ⇝_W^Δ w   \text{ em } G\text{,   mas }  s ⇝_W^Δ w  \text{ não vale em }G − v.
$$

**A exclusão de $s$ e $w$ é essencial.** Sem ela, todo ator com algum evento
incidente seria corte para pares que o têm como extremo: remover $v$ remove os
próprios eventos de $v$ e destrói trivialmente $v ⇝ w$. O análogo estático é o
vértice de corte, que também é definido por pares que não o contêm.

### 3.2 Certificado por par — A2

$[D]$ $v$ é um **corte de ator para o par $(s,w)$** se $v ∉ {s,w}$, $s ≠ w$,
$s ⇝_W^Δ w$ em $G$, e **todo** caminho time-respecting de $s$ a $w$ em $W$ usa
ao menos um evento incidente a $v$.

$[P]$ A1 vale para $v$ sse existe um par $(s,w)$ para o qual A2 vale.

**Prova.** (⇒) Se remover $v$ destrói $s ⇝ w$, então nenhum caminho de $s$ a
$w$ evita $S_v$; logo todo caminho usa $S_v$. (⇐) Se todo caminho usa $S_v$,
remover $S_v$ remove todos os caminhos, logo $s ⇝ w$ falha em $G − v$. ∎

O certificado auditável de um corte de ator é o par $(s,w)$ mais a verificação de
que $s ⇝ w$ sobrevive em $G$ e falha em $G − v$.

### 3.3 Dominador de grupo — A3

$[D]$ Em $D_ev^s$, dizemos que $S_v$ **domina** $ω_w$ se todo caminho de $r_s$ a
$ω_w$ contém ao menos um nó de $S_v$.

$[P]$ A2 vale para $(s,w)$ sse $S_v$ domina $ω_w$ em $D_ev^s$.

**Prova.** Pelo Lema 1, caminhos $r_s → ω_w$ correspondem a caminhos temporais
de $s$ a $w$; pelo Lema 2, usar um evento de $S_v$ é usar um nó de $S_v$. As duas
afirmações são a mesma. ∎

**Não é um dominador de nó.** A3 é um dominador de **conjunto**. Trocar $S_v$
por um único nó exigiria contrair as ocorrências de $v$, o que cria ciclos
(§2.4, T6). Este é o ponto conceitual central do memo.

### 3.4 Multiplicidade do corte — A4

$[D]$ Para $v ∉ {s,w}$ com $s ⇝_W^Δ w$, a **multiplicidade** de $v$ no par
$(s,w)$ é

$$
κ_v(s,w) = min { |A| : A ⊆ S_v \text{ e todo caminho }s → w \text{ usa } A },
$$

com $κ_v(s,w) = ∞$ se $s ⇝ w$ não vale ou se nenhum subconjunto de $S_v$ separa
o par. Equivalentemente, $κ_v(s,w)$ é o menor número de eventos incidentes a $v$
cuja remoção destrói $s ⇝ w$.

Consequências:

- $v$ é corte de ator para $(s,w)$ sse $κ_v(s,w) < ∞$;
- $κ_v(s,w) = 1$ sse algum evento incidente a $v$ é corte de evento para
  $(s,w)$. Nesse caso, a aproximação conservadora por cortes de evento é exata;
- $κ_v(s,w) > 1$ significa que o corte é **genuinamente de grupo**: nenhum
  evento sozinho basta. $R1$ tem $κ = 2$.

$κ$ é uma métrica de interpretabilidade, não apenas um detalhe técnico. Ela
separa "gargalo de uma interação" de "gargalo do ator como um todo".

### 3.5 Corte de evento — B1

$[D]$ Um evento $e ∈ E$ é um **corte temporal de evento** em $(W, Δ)$ se
existem $s, w ∈ V$, $s ≠ w$, com $s ⇝_W^Δ w$ em $G$ e $s ⇝_W^Δ w$ falso em
$G − e$.

Não há exclusão de $s$ ou $w$ em relação aos extremos de $e$. Um evento é uma
interação, e o análogo correto é a **ponte** (aresta de corte), não o vértice de
corte. Em $D_ev$, $e$ é um nó; a remoção é de nó, mas o significado é de aresta.

**Cortes triviais.** Se o par testemunha $(s,w)$ tem $s$ com um único evento de
partida ou $w$ com um único evento de chegada, o corte é *trivial por grau do
par*. A distinção é do par, não do evento: $e_3$ em $R5$ é trivial porque $b$
tem uma única chegada, e $e_4$ porque $b$ tem uma única partida. O conjunto de
cortes não muda; o rótulo vai em um campo separado (`trivial`). Isso corrige a
aplicação desigual da regra em versões anteriores do memo.

### 3.6 Corte de transição — B2

$[D]$ Seja $a = (e_i, e_j)$ um **arco de continuação**, isto é,
$head(e_i) = tail(e_j)$. $a$ é um **corte temporal de transição** se existem
$s, w ∈ V$, $s ≠ w$, com $s ⇝_W^Δ w$ em $G$ e tais que todo caminho de $r_s$ a
$ω_w$ usa $a$.

Apenas arcos de continuação entram na definição. Os arcos artificiais
$r_s → e$ e $e → ω_w$ são artefatos de fonte/sorvedouro e, se reportados, vão em
uma categoria separada.

**Terminologia.** "Ponte" em grafo dirigido é ambíguo: *strong bridge* na
literatura de Italiano et al. significa remoção que aumenta o número de
componentes fortemente conexas. O objeto deste memo é mais fraco e mais
específico: um arco que está em **todos** os caminhos de uma fonte a um alvo.
Chamamos isso de **arco de corte de alcançabilidade**, nunca de strong bridge.

### 3.7 Quantificadores globais

Fixado $v$, há quatro leituras possíveis. Elas **não** são equivalentes, e a
diferença importa para a redução ao estático. Em todas, $v$ é corte para o par
$(s,w)$ no sentido de A2, com $s ≠ w$ e $v ∉ {s,w}$.

| ID | Nome | Quantificador | Observação |
|---|---|---|---|
| E | existencial (primária) | $∃s ∃w$ | é a que se reduz ao vértice de corte (T1) |
| S | fonte-relativa | $∃w$ para um $s$ fixo | noção natural para dominadores |
| US | universal por fonte | $∀s ∃w_s$ | mais forte que E; alvo pode depender de $s$ |
| UT | universal por alvo | $∃w ∀s$ | mais forte que E; alvo fixo, todas as fontes |

Relações: $UT ⇒ E$ e $US ⇒ E$ (com testemunha não vazia); E não implica US nem
UT. $UT$ e $US$ não são equivalentes em geral.

**Correção em relação aos planos.** $plans/01$ chama de "universal" a noção
"vale para toda fonte" e diz que ela é computável com uma super-fonte. Isso
descreve $UT$ (todas as fontes até um alvo fixo), não $US$ (para cada fonte, um
alvo possivelmente diferente). A super-fonte global computa $UT$; $US$ exige
quantificação por fonte. A noção primária continua sendo E, por T1.

### 3.8 Convenções de trivialidade

- **Ator:** $s, w ≠ v$ e $s ≠ w$. Sem isso, todo ator é corte de si mesmo.
- **Evento e transição:** não se excluem extremos; a analogia é com pontes.
  Sinalizar separadamente cortes triviais por grau de fonte/alvo.
- **Pares inalcançáveis:** não geram corte; a definição exige $s ⇝ w$ em $G$.
- **Eventos simultâneos:** o desempate por $id$ é parte da instância e da ordem
  $≺$; dois desempates diferentes podem gerar rótulos diferentes e devem ser
  testados.
- **$Δ = 0$:** só há transferência instantânea; é o regime mais restritivo e
  produz mais cortes.

---

## 4. Relações entre as noções

### 4.1 Hierarquia

$$
\text{transição} ──(\text{ evento-cauda })──► evento ──(\text {se o par evita v})──► \text{ator}
$$

As implicações para a direita valem; as reversas falham em geral.

$[P]$ **Transição ⇒ evento.** Se todo caminho de $s$ a $w$ usa o arco
$a = (e_i, e_j)$, então todo caminho usa o nó $e_i$; logo $e_i$ é corte de evento
para o mesmo par. ∎

$[P]$ **Evento ⇒ ator, condicionalmente.** Se $e$ é corte de evento para
$(s,w)$ e $e ∈ S_v$ com $v ∉ {s,w}$, então $v$ é corte de ator para $(s,w)$:
remover $v$ remove $e$, destruindo todos os caminhos. ∎

As recíprocas falham:

- **Ator ⇏ evento:** $R1$ (dois caminhos pelo mesmo ator em tempos distintos). O
  ator é corte, mas nenhum evento isolado é.
- **Evento ⇏ ator:** $R2$ (um único evento $u → v$). O evento é corte; $u$ e $v$
  não são cortes de ator porque os únicos pares afetados têm $u$ ou $v$ como
  extremo.
- **Evento ⇏ transição:** $R3$ (gargalo de fusão). Um evento de chegada é corte,
  mas há dois arcos de entrada e nenhum sozinho é necessário.
- **Transição ⇒ evento:** sempre, pelo primeiro $[P]$; a reversa é que falha.

### 4.2 Estático versus temporal

$[P]$ **Vértice de corte ⇒ corte de ator.** Seja $G$ não-dirigido e $G_t$ uma
temporalização com o mesmo grafo subjacente. Se $v$ é vértice de corte de $G$ e
existem $s,w$ em componentes diferentes de $G − v$ com $s ⇝_W^Δ w$ em $G_t$,
então $v$ é corte de ator para $(s,w)$.

**Prova.** Todo caminho temporal projeta-se em um caminho (walk) estático. Como
$s$ e $w$ estão em componentes diferentes de $G − v$, todo walk de $s$ a $w$
passa por $v$; logo todo caminho temporal usa um evento incidente a $v$. ∎

A hipótese de alcançabilidade é necessária: se nenhum par separado for
temporalmente alcançável, não há corte a testemunhar. T1 garante essa existência
ao disponibilizar todas as arestas em todos os tempos.

$[P]$ **Ponte ⇒ corte de evento (temporalização fina).** Se $G_t$ tem exatamente
um evento por aresta, e ${u,v}$ é ponte de $G$, então o evento correspondente é
corte de evento.

**Prova.** Seja $e = (u,v,t)$. Como ${u,v}$ é ponte, não existe caminho estático
de $u$ a $v$ que evite a aresta. Qualquer caminho temporal de $u$ a $v$ projetaria
em tal caminho, contradição; logo $e$ é necessário, e removê-lo destrói
$u ⇝ v$. ∎

As recíprocas falham: o tempo pode criar cortes que não existem no grafo
estático. $R5$ é o caso mínimo: o grafo subjacente tem um ciclo, mas a ordenação
temporal torna $a$ um corte de ator e $e_1$, $e_2$ cortes de evento. Isso é
exatamente o fenômeno que justifica a noção temporal; não é um artefato.

### 4.3 Não transitividade da alcançabilidade

$R$ **não é transitiva** (contrariando uma frase de $plans/01$). Em $R10$,
$u ⇝ v$ e $v ⇝ w$, mas $u ⇝ w$ falha porque o evento $v → w$ ocorre antes do
evento $u → v$. A composição de alcançabilidade por atores não é válida; é
preciso carregar tempo (ou usar o DAG de eventos). Qualquer algoritmo que
compõe conjuntos de atores sem tempo está errado.

### 4.4 Tabela de correspondência

| Estático | Temporal (este memo) | Objeto em $D_ev$ | Observação |
|---|---|---|---|
| vértice de corte | corte de ator (A1) | conjunto $S_v$ | grupo, não nó |
| aresta de corte (ponte) | corte de evento (B1) | nó $e$ | remoção de interação |
| — | corte de transição (B2) | arco $a$ | continuação no ator |
| árvore de dominadores | árvore por fonte $T_s$ | $idom_s$ | uma por fonte |
| block-cut tree | não definido | — | aberto (§9) |
| 2-conectividade | não definida | — | aberto (§9) |

---

## 5. Teoremas e proposições

### T1 — Redução ao estático (nível de ator)

**Enunciado.** Seja $G = (V, E_G)$ um grafo não-dirigido conexo com $|V| = n ≥ 3$.
Construa $G★$ com os mesmos atores e, para cada aresta ${u,v} ∈ E_G$ e cada
$t ∈ {1, ..., n}$, os eventos $(u,v,t)$ e $(v,u,t)$. Tome $Δ = ∞$ e
$W = [1,n]$. Então, para todo $v ∈ V$:

$$
v \text{ é vértice de corte de } G   ⇔   v \text{ é corte temporal de ator em } G★.
$$

**Prova (esboço).**

(⇒) Se $v$ é vértice de corte, existem $s,w$ em componentes diferentes de
$G − v$; como $n ≥ 3$, podemos escolher $s,w ≠ v$. Todo caminho temporal de $s$
a $w$ projeta-se em um walk estático, que passa por $v$; logo usa um evento
incidente a $v$. Remover $v$ destrói $s ⇝ w$.

(⇐) Se $v$ não é vértice de corte, $G − v$ é conexo. Para quaisquer $s,w ≠ v$,
existe um caminho simples em $G − v$ com no máximo $n − 1$ arestas. Como cada
aresta tem eventos em todos os tempos $1..n$, percorra o caminho em ordem
crescente de tempo, usando no máximo $n − 1$ eventos. O resultado é um caminho
temporal em $G★ − v$; logo $v$ não separa $s$ de $w$. ∎

**Observações.**

1. A grade finita ${1,...,n}$ basta para o teorema; não é preciso tempo
   contínuo. Isso torna T1 testável por código.
2. A direção (⇒) não usa "todas as arestas em todos os tempos": vale para
   qualquer temporalização em que o par separado seja temporalmente alcançável.
   A espessura temporal garante a existência desse par. Só a direção (⇐) precisa
   da espessura para realizar o caminho alternativo. Portanto, em geral,
   **cortes estáticos estão contidos em cortes temporais** (quando o par
   separado é alcançável), e a igualdade é o caso degenerado de T1.
3. T1 vale para a noção existencial E. **UT não se reduz** ao vértice de corte:
   em dois triângulos unidos por $v$, nenhum alvo fixo $w$ é separado de todas as
   fontes. **US** coincide com vértice de corte no caso estático não-dirigido
   (todo $s$ tem alvo em outro componente de $G − v$), mas em grafos temporais é
   estritamente mais forte que E ($R9$) e sofre de vacuidade: uma fonte isolada
   derruba US para todo $v$. Isso confirma a decisão D10: E é primária; US e UT
   são métricas secundárias, com UT computável por super-fonte e US exigindo
   quantificação por fonte.

### T2 — Equivalência A1 ⇔ A2 ⇔ A3

**Enunciado.** Para $(W, Δ)$ fixos e $v ∉ {s,w}$, são equivalentes:

1. $v$ é corte de ator para $(s,w)$ (A1/A2);
2. todo caminho $s → w$ usa $S_v$ (A2);
3. $S_v$ domina $ω_w$ em $D_ev^s$ (A3).

**Prova.** 1 ⇔ 2 é §3.2; 2 ⇔ 3 é §3.3, via Lemas 1 e 2. ∎

**Cuidado.** A prova usa a exclusão $v ∉ {s,w}$. Sem ela, a equivalência falha:
$S_v$ sempre "domina" $ω_v$ de forma trivial, mas isso não é um corte no sentido
estático.

### T3 — Evento versus ponte

**Enunciado (versão precisa).** Seja $G_t$ uma temporalização fina de $G$
(exatamente um evento por aresta, direção escolhida).

1. Se ${u,v}$ é ponte de $G$, o evento correspondente é corte de evento em
   $G_t$, para o par $(u,v)$ ou $(v,u)$, conforme a direção.
2. A recíproca falha: $R5$ tem um corte de evento cuja aresta não é ponte.
3. A recíproca vale sob a condição adicional de que **nenhum** caminho
   alternativo em $G − {u,v}$ seja realizável como caminho time-respecting.

**Prova.** (1) é §4.2. (2) é $R5$: ${s,a}$ pertence ao ciclo $s-a-w-b-s$, mas
$e_1 = s → a$ é corte porque o único caminho alternativo $s → b → w$ é
temporalmente impossível ($b → w$ ocorre antes de $s → b$). (3) é a definição de
corte aplicada a $G − e$: se existe um caminho alternativo temporal, $e$ não é
corte; se nenhum existe, é. ∎

**Correção em relação aos planos.** $plans/01$ enuncia T3 com "sse" e uma
condição vaga ("sob condições de não haver caminho alternativo com tempo
compatível"). O "sse" é forte demais: ponte ⇒ corte de evento é sempre verdade;
corte de evento ⇒ ponte só vale sob a condição explícita acima. A versão deste
memo é a que deve ser provada e testada.

### T4 — Transição como arco de corte

**Enunciado.** Em $D_ev^s$, um arco de continuação $a$ é corte de transição sse
existem $w$, $w ≠ s$, com $ω_w$ alcançável a partir de $r_s$ e $a$ em todos os
caminhos $r_s → ω_w$. A remoção de $a$
corresponde a proibir a continuação no ator $tail(e_j) = head(e_i)$ entre a
chegada $e_i$ e a partida $e_j$, mantendo ambos os eventos.

**Prova.** A primeira parte é a definição de arco de corte de alcançabilidade.
A segunda é a leitura do arco no DAG: $e_i → e_j$ existe exatamente quando
$head(e_i) = tail(e_j)$ e a espera é válida; removê-lo remove essa continuação
sem remover os eventos. ∎

**Algoritmo.** Node-splitting ($x → x_{in} → x_{out}$) transforma cortes de arco em
cortes de nó; depois, dominadores usuais. Custo $O(N + M)$ por fonte após a
transformação. Alternativa: dominadores de aresta diretamente.

**Cuidado.** $a$ ser corte de transição implica que seu evento-cauda $e_i$ é
corte de evento (T4 + §4.1), mas o inverso falha ($R3$). Não confundir os dois
rótulos.

### T5 — Monotonicidade por par e não monotonicidade global

**Enunciado (a) — monotonicidade por par.** Fixe $s,w,v$ com $v ∉ {s,w}$ e
$s ⇝ w$ em $W_1$. Se $v$ não é corte para $(s,w)$ em $W_1$, então $v$ não é
corte para $(s,w)$ em qualquer $W_2 ⊇ W_1$ (e o mesmo vale ao crescer $Δ$).

**Prova.** Se $v$ não é corte, existe um caminho $s → w$ em $G|_W1 − v$. Esse
caminho também existe em $G|_W2 − v$; logo $v$ continua não sendo corte. ∎

**Enunciado (b) — não monotonicidade global.** O conjunto de cortes de ator
(sobre todos os pares) não é monótono sob crescimento da janela: podem
desaparecer cortes e podem aparecer cortes.

**Prova por construção.** Desaparecimento: $R8a$ (em $W_1$, $a$ é o único
caminho; em $W_2$, um novo caminho por $b$ contorna $a$). Aparecimento: $R8b$
(em $W_1$, o par $(s,x)$ nem é alcançável; em $W_2$, o único caminho é via $a$,
que passa a ser corte). ∎

**Consequências.**

- Para um par fixo, "ser corte" é decrescente com a janela; para o conjunto
  global, não.
- Janelas deslizantes não são aninhadas (perdem eventos antigos), então o status
  pode oscilar no tempo mesmo para um par fixo.
- É preciso definir **persistência** e **taxas de aparecimento/desaparecimento**
  (§8), em vez de tratar "corte" como atributo fixo do ator.

### T6 — Corte de ator é um corte de grupo

**Enunciado (informal).** Não existe contração de todas as ocorrências de um
ator em um único nó que preserve simultaneamente a alcançabilidade temporal e a
aciclicidade do DAG.

**Prova (esboço).** Considere o ciclo temporal $v → a → b → v$ com tempos
crescentes. Em $D_ev$, ele é um caminho, não um ciclo. Contrair os nós de $S_v$
(que incluem o evento $v → a$ e o evento $b → v$) em um único nó cria o ciclo
$v → a → b → v$. Qualquer contração que evite o ciclo precisa remover um arco e
perde alcançabilidade. ∎

**Consequência.** A caracterização correta é A3 (dominador de conjunto). A
multiplicidade $κ_v$ (§3.4) mede o quanto o corte é genuinamente de grupo. $R1$
mostra $κ = 2$: o ator é corte, mas nenhum evento isolado é. Isso é provavelmente
a observação central do capítulo de definições.

---

## 6. Exemplos e não-exemplos

Notação compacta: $x→y@t$ é o evento $(x,y,t)$. Salvo indicação contrária,
$Δ = ∞$.

### R1 — Corte de ator sem corte de evento (grupo)

Eventos: $s→a@1$, $a→w@2$, $s→a@5$, $a→w@6$. $W=[0,10]$.

Caminhos $s→w$: $(e1,e2)$, $(e1,e4)$, $(e3,e4)$. O caminho $(e3,e2)$ é
temporalmente impossível.

| Rótulo | Resultado | Testemunha |
|---|---|---|
| ator | $a$ | $(s,w)$ |
| evento | nenhum | — |
| transição | nenhuma | — |
| $κ_a(s,w)$ | $2$ | ${e1,e3}$ ou ${e2,e4}$ |

**Por quê.** Remover $a$ remove os quatro eventos e destrói $s⇝w$. Nenhum evento
isolado é necessário: cada um tem um caminho alternativo. Este é o exemplo
canônico de corte de grupo: $S_a$ domina $ω_w$, mas nenhum nó de $S_a$ domina
sozinho.

### R2 — Corte de evento sem corte de ator (ponte)

Eventos: $u→v@1$; ator $z$ isolado. $W=[0,5]$.

| Rótulo | Resultado | Testemunha |
|---|---|---|
| ator | nenhum | — |
| evento | $e$ | $(u,v)$ |
| transição | nenhuma | — |

**Por quê.** Remover $e$ destrói $u⇝v$, então $e$ é corte de evento. Mas os
únicos pares afetados têm $u$ ou $v$ como extremo, e cortes de ator excluem
extremos. É o análogo exato de uma ponte cujos extremos não são articulações.

### R3 — Corte de evento sem corte de transição (fusão)

Eventos: $s→a@1$, $s→a@2$, $a→w@3$. $W=[0,5]$.

| Rótulo | Resultado | Testemunha |
|---|---|---|
| ator | $a$ | $(s,w)$, $κ=1$ |
| evento | $e3$ | $(s,w)$ |
| transição | nenhuma | — |

**Por quê.** $e3$ é o único evento de chegada a $w$; removê-lo destrói o par.
Mas há dois arcos de entrada em $e3$ ($e1→e3$ e $e2→e3$), e nenhum sozinho é
necessário. O gargalo é de **fusão**, não de continuação.

### R4 — Cadeia: evento e transição

Eventos: $s→a@1$, $a→b@2$, $b→w@3$. $W=[0,5]$.

| Rótulo | Resultado | Testemunha |
|---|---|---|
| ator | $a$, $b$ | $(s,w)$, $κ=1$ |
| evento | $e1$, $e2$, $e3$ | $(s,w)$ |
| transição | $(e1,e2)$, $(e2,e3)$ | $(s,w)$ |

**Por quê.** Há um único caminho. Cada evento e cada continuação é necessário.
É o caso base para testar a implementação: todos os rótulos devem coincidir com
a intuição.

### R5 — O tempo cria cortes que o grafo estático não tem

Eventos: $s→a@1$, $a→w@2$, $s→b@3$, $b→w@2$. $W=[0,5]$.

O grafo subjacente é o ciclo $s-a-w-b-s$, que não tem vértice de corte nem
ponte. A ordenação temporal, porém, invalida o caminho por $b$: $b→w$ ocorre
antes de $s→b$.

| Rótulo | Resultado | Testemunha |
|---|---|---|
| ator | $a$ | $(s,w)$, $κ=1$ |
| ator | $b$ **não** | caminho por $a$ sobrevive |
| evento | $e1$, $e2$ | $(s,w)$ |
| evento | $e3$ para $(s,b)$; $e4$ para $(b,w)$ | triviais por grau |
| transição | $(e1,e2)$ | $(s,w)$ |

**Por quê.** Este é o contraexemplo mínimo para a recíproca de §4.2. Também
mostra que o corte de ator não é apenas uma importação do caso estático: ele
depende genuinamente da ordem temporal. Para o par $(s,w)$, só $e1$ e $e2$ são
cortes; $e3$ e $e4$ são cortes de evento para pares que têm $b$ como extremo e
devem ser estratificados como triviais por grau.

### R6 — Betweenness alta, nenhum corte

Eventos: $s→a@1$, $a→w@2$, $s→b@1$, $b→w@2$. $W=[0,5]$.

Dois caminhos internamente disjuntos. $a$ e $b$ estão cada um em metade dos
caminhos, mas nenhum é corte para $(s,w)$; nenhum evento é corte para $(s,w)$;
nenhuma transição é corte para $(s,w)$.

| Rótulo | Resultado |
|---|---|
| ator | nenhum para $(s,w)$ |
| evento | nenhum para $(s,w)$; todos triviais nos pares com $a$ ou $b$ |
| transição | nenhuma para $(s,w)$ |

**Por quê.** Betweenness mede participação em caminhos, não necessidade.
Betweenness positiva não implica corte; todo corte tem betweenness positiva,
mas a recíproca falha. É o contraexemplo de $E4$ em $plans/04$. Os eventos
$e1$–$e4$ são cortes triviais para pares que têm $a$ ou $b$ como extremo, porque
cada um desses atores tem grau 1; isso não cria um corte para $(s,w)$.

### R7 — Assimetria direcional

Eventos: $s→v@1$, $v→w@2$, $w→y@3$, $y→s@4$. $W=[0,6]$.

Ciclo temporal dirigido. $v$, $w$ e $y$ são cortes para algum par; $s$ não é.
As direções diferem:

| Rótulo | Resultado | Testemunha |
|---|---|---|
| ator | $v$ é corte | $(s,w)$ |
| ator | $v$ **não** é corte | $(w,s)$: $w→y→s$ evita $v$ |
| ator | $y$ é corte | $(w,s)$ |
| ator | $y$ **não** é corte | $(s,w)$: $s→v→w$ evita $y$ |
| ator | $w$ é corte | $(v,y)$: único caminho $v→w→y$ |
| evento | $e1,e2,e3,e4$ | pares correspondentes |
| transição | $(e1,e2)$, $(e2,e3)$, $(e3,e4)$ | pares correspondentes |

**Por quê.** $s⇝w$ não implica $w⇝s$, e o status de corte também não. A noção
precisa distinguir fonte e destino; forçar simetria destruiria a informação.

### R8a — O corte desaparece quando a janela cresce

$W_1=[0,4]$: $s→a@1$, $a→w@2$. $a$ é corte para $(s,w)$, $κ=1$.

$W_2=[0,10]$: acrescentam-se $s→b@5$, $b→w@6$. Agora há um caminho por $b$;
$a$ deixa de ser corte para $(s,w)$, e nenhum evento é corte para $(s,w)$.
Eventos de grau 1 continuam sendo cortes triviais para pares que os têm como
única entrada/saída do ator, mas isso não restaura um corte para $(s,w)$.

### R8b — O corte aparece quando a janela cresce

$W_1=[0,4]$: $s→b@1$, $b→w@2$; $a$ e $x$ sem eventos. O par $(s,x)$ não é
alcançável; $a$ não é corte.

$W_2=[0,10]$: acrescentam-se $s→a@5$, $a→x@6$. O único caminho $s→x$ é via
$a$; logo $a$ passa a ser corte para $(s,x)$.

**R8a + R8b** provam a não monotonicidade global de T5: o conjunto de cortes não
cresce nem decresce de forma monótona com a janela. Para um par fixo, porém, o
status só pode desaparecer (T5a).

### R9 — Existencial sem universal

Eventos: $s1→v@1$, $v→w@2$, $s2→w@1$. $W=[0,4]$.

| Rótulo | Resultado | Testemunha |
|---|---|---|
| ator | $v$ é corte existencial | $(s1,w)$ |
| ator | $v$ **não** é universal | $s2→w$ evita $v$ |
| evento | $e1$, $e2$ | $(s1,w)$ |
| evento | $e3$ | $(s2,w)$ |
| transição | $(e1,e2)$ | $(s1,w)$ |

**Por quê.** $v$ separa uma fonte, não todas. É a distinção entre E, US e UT de
§3.7. Uma super-fonte global não detecta $v$ como "universal", porque $s2$
escapa; mas E detecta, e E é a noção que se reduz ao estático. O arco $e1→e2$
também é corte de transição para $(s1,w)$: é a única continuação no caminho.
A versão anterior do memo dizia "—"; a verificação por código corrigiu.

### R10 — Alcançabilidade não é transitiva

Eventos: $u→v@5$, $v→w@1$. $W=[0,10]$.

$u⇝v$ (pelo evento das 5h) e $v⇝w$ (pelo evento das 1h), mas $u⇝w$ falha: o
único evento de $v$ para $w$ ocorre antes de $u$ chegar a $v$.

| Rótulo | Resultado | Testemunha |
|---|---|---|
| ator | nenhum | pares afetados têm extremos $u$/$v$ |
| evento | $e1$, $e2$ | $(u,v)$ e $(v,w)$ |
| transição | nenhuma | não há arco $e1→e2$ (tempo decresce) |

**Por quê.** Composição de alcançabilidade por atores é inválida. Este exemplo
deve estar na suíte de testes como caso de regressão: qualquer implementação que
feche transitivamente $R$ falha aqui.

### Resumo

| ID | Ator | Evento | Transição | Lição |
|---|---|---|---|---|
| R1 | $a$ ($κ=2$) | — | — | grupo |
| R2 | — | $e$ | — | ponte ≠ articulação |
| R3 | $a$ ($κ=1$) | $e3$ | — | fusão |
| R4 | $a,b$ | $e1,e2,e3$ | duas | cadeia |
| R5 | $a$ | $e1,e2$ | $(e1,e2)$ | tempo cria corte |
| R6 | — | — para $(s,w)$ | — | betweenness ≠ corte |
| R7 | $v,w,y$ | todos | três | assimetria |
| R8a | $a$ só em $W_1$ | muda | muda | desaparece |
| R8b | $a$ só em $W_2$ | muda | muda | aparece |
| R9 | $v$ (E, não US/UT) | $e1,e2,e3$ | $(e1,e2)$ | quantificador |
| R10 | — | $e1,e2$ | — | não transitividade |

---

## 7. Algoritmos de rotulagem

### 7.1 Alcançabilidade

Versão de varredura temporal, $O(N)$ por fonte depois da ordenação:

```python
NEG_INF = float("-inf")

def reachable_actors(events, source, t0, t1, delta):
    # events ordenados por (t, id) e filtrados para [t0, t1]
    latest = {source: NEG_INF}
    for e in events:
        a = latest.get(e.u)
        if a is None:
            continue
        if a != NEG_INF and e.t - a > delta:
            continue
        if e.v == source:
            continue          # a fonte pode começar em qualquer instante
        if e.v not in latest or e.t > latest[e.v]:
            latest[e.v] = e.t
    return latest
```

**Correção (2026-11-19).** A versão anterior guardava a chegada mais cedo. Com
$Δ$ finito isso está errado: a restrição é $t_j − a ≤ Δ$, então a chegada mais
tardia domina. Exemplo: $s→v@1$, $s→v@10$, $v→w@12$, $Δ=2$; chegar às 1 não
permite a partida às 12, chegar às 10 permite. A fonte também não deve ser
atualizada por um ciclo de volta a ela, porque um caminho pode começar em $s$ em
qualquer instante. A chegada mais cedo $δ$ continua sendo uma feature, não o
estado de alcançabilidade. O código é comparado com BFS no DAG em
`tests/test_reachability.py`.

**Empates de timestamp.** A convenção $≺$ ordena eventos simultâneos por $id$.
A varredura em ordem $(t,id)$ implementa exatamente essa convenção: uma
transferência no mesmo instante só é permitida se o evento de chegada precede o
de partida na ordem total. Se a aplicação exigir transferências simultâneas em
qualquer ordem, $D_ev$ deixa de ser acíclico; nesse caso use condensação de SCC
ou dominadores gerais (Lengauer–Tarjan), não o algoritmo de DAG. A escolha do
desempate é parte da definição e deve ser reportada com os rótulos.

Versão de referência, sobre o DAG:

```python
def reachable(dag, root):
    seen, stack = {root}, [root]
    while stack:
        x = stack.pop()
        for y in dag.succ[x]:
            if y not in seen:
                seen.add(y)
                stack.append(y)
    return seen
```

### 7.2 Oráculo de cortes de ator

```python
def actor_cuts_oracle(events, actors, t0, t1, delta):
    base = {s: reachable_actors(events, s, t0, t1, delta)
            for s in actors}
    cuts, witness = set(), {}
    for v in actors:
        kept = [e for e in events if v != e.u and v != e.v]
        after = {s: reachable_actors(kept, s, t0, t1, delta)
                 for s in actors if s != v}
        for s in actors:
            if s == v:
                continue
            for w in actors:
                if w == s or w == v:
                    continue
                if w in base[s] and w not in after[s]:
                    cuts.add(v)
                    witness[v] = (s, w)
                    break
            if v in cuts:
                break
    return cuts, witness
```

Complexidade: $O(|V| · |S| · N)$ com a varredura, ou
$O(|V| · |S| · (N+M))$ com BFS. É o oráculo para $N ≤ 50$; não é o algoritmo de produção.

### 7.3 Cortes de evento por dominadores

```python
def dag_idom(dag, root):
    idom = {root: root}
    for w in dag.topo_order()[1:]:
        preds = [p for p in dag.pred[w] if p in idom]
        if not preds:
            continue
        x = preds[0]
        for p in preds[1:]:
            x = lca_in_partial_tree(idom, x, p)
        idom[w] = x
    return idom

def event_cuts_for_source(dag, root, targets):
    idom = dag_idom(dag, root)
    cuts = set()
    for w in targets:                 # nós omega_w, w != fonte
        x = idom[w]
        while x != root:
            if dag.is_event_node(x):
                cuts.add(x)
            x = idom[x]
    return cuts
```

A versão acima é $O(N²)$ no pior caso; marcar subárvores com contadores de
alvos reduz para $O(N+M)$. Para todas as fontes, una os conjuntos. Os nós
artificiais $r_s$ e $ω_*$ nunca entram no resultado.

### 7.4 Cortes de transição

1. Subdivida cada arco de continuação $(e_i,e_j)$ com um nó $n_a$:
   $e_i → n_a → e_j$.
2. Calcule dominadores em $D_ev^s$ subdividido.
3. $n_a$ é corte de transição para a fonte $s$ sse $n_a$ é ancestral próprio de
   algum $ω_w$ ($w ≠ s$).
4. Filtre nós artificiais e una os resultados sobre as fontes.

Custo $O(N+M)$ por fonte. O mesmo procedimento responde “quais arcos são necessários”, sem testar arco por arco.

### 7.5 Multiplicidade $κ$

Para auditoria em grafos pequenos, $κ_v(s,w)$ é um corte mínimo de vértices em
$D_ev^s$ com capacidades:

- capacidade $1$ para cada nó de $S_v$;
- capacidade $K+1$ para os demais nós de evento, com $K = |S_v|$;
- capacidade infinita para $r_s$ e $ω_w$;
- node-splitting para transformar capacidade de nó em capacidade de arco.

Então $κ_v(s,w) ≤ K$ sse $v$ é corte para $(s,w)$; o valor do fluxo máximo é
$κ_v(s,w)$. Custo $O(|V|² · MF(N,M))$, inviável para produção, útil para
verificar $R1$ ($κ=2$) e $R3$ ($κ=1$). O algoritmo de produção para ator continua
sendo o oráculo/ bitsets; a caracterização por fluxo é a definição operacional
de $κ$, não a implementação principal.

Implementado em `tgbiconn/features.py` (`kappa_flow`, `kappa_table`). A checagem
`scripts/08_features_check.py` compara a versão por fluxo com `oracle.kappa` em
40 streams e $Δ ∈ {0,1,∞}$; a saída fica em
`results/metrics/features_checks.json`.

### 7.6 Complexidade

| Operação | Custo | Observação |
|---|---|---|
| construir $D_ev^s$ | $O(N log N + M)$ | ordenação + arcos |
| alcançabilidade, uma fonte | $O(N)$ varredura / $O(N+M)$ BFS | empates exigem cuidado |
| alcançabilidade, todas as fontes | $O(\|S\|(N+M))$ | bitsets na prática |
| $idom$, uma fonte, DAG | $O(N+M)$ | LCA |
| cortes de evento, todas as fontes | $O(\|S\|(N+M))$ | união |
| cortes de transição, todas as fontes | $O(\|S\|(N+M))$ | node-splitting |
| cortes de ator, oráculo | $O(\|V\|·\|S\|·(N+M))$ | pequeno porte |
| $κ$ por fluxo | $O(\|V\|²·MF)$ | auditoria |
| memória | $O(N+M)$ | sem matriz densa |

### 7.7 Formato de saída

```json
{
  "schema": "tgbiconn.labels/1",
  "graph": {"n_actors": 4, "n_events": 4, "hash": "sha256:..."},
  "window": [0, 10],
  "delta": "inf",
  "tie_break": "id",
  "actor_cuts": [
    {"actor": "a", "witness": ["s", "w"], "kappa": 2}
  ],
  "event_cuts": [
    {"event": 3, "witness": ["s", "w"]}
  ],
  "transition_cuts": [
    {"tail_event": 1, "head_event": 2, "witness": ["s", "w"]}
  ],
  "trivial": {"event_cuts": [1], "rule": "fonte do par com grau 1 ou alvo com grau 1"},
  "algorithm": "oracle",
  "runtime_ms": 0.42
}
```

Regras: todo rótulo tem testemunha; todo número vem de um arquivo como este;
$hash$ cobre eventos ordenados por $(t,id)$, $W$ e $Δ$. Sem isso, o rótulo não é reproduzível.
O conjunto global e o conjunto de um par consultado são coisas diferentes; o
oráculo devolve os dois (`scripts/01_verify_examples.py`).

---

## 8. Persistência e estabilidade

Cortes não são atributos fixos: eles dependem da janela (T5). Para medir
criticalidade ao longo de um stream, use janelas deslizantes
$W_t = [t − L, t]$ com passo $h$.

$[D]$ Para um ator $v$, o indicador é

$$
I_v(t) = 1   \text{ se } v \text{ é corte de ator em } (W_t, Δ) \text{ , }
         0   \text{ caso contrário}.
$$

$[D]$ A **persistência** de $v$ em $[T_0,T_1]$ é a fração de tempo em que o
indicador vale:

$$
P(v) = (1/(T_1 − T_0)) · ∫_{T_0}^{T_1} I_v(t) dt,
$$

ou a média discreta sobre as janelas amostradas. $[D]$ As **taxas de
aparecimento e desaparecimento** são o número de transições $0→1$ e $1→0$ por
unidade de tempo.

$[D]$ A versão por par, $I_{v,s,w}(t)$, e a persistência por par são análogas.
Elas são mais informativas: um ator pode ser corte persistente para um par e
efêmero para outro.

**Leitura correta.** Para um par fixo e janelas aninhadas, $I$ é decrescente
(T5a); para janelas deslizantes, o esquecimento de eventos antigos quebra o
aninhamento e permite oscilação. Portanto, persistência não é redundante com
"ser corte": ela mede robustez temporal.

**Estabilidade sob ruído.** $[?]$ Não está definida. Uma candidata é a fração de
rótulos preservados sob perturbação $|t' − t| ≤ ε$, ou a distância de Jaccard
entre os conjuntos de cortes antes e depois. Qualquer definição precisa fixar
$ε$, $L$, $h$ e a política de empates; sem isso, o número não é comparável. Este
item fica para $plans/04$.

---

## 9. O que não está definido aqui

| ID | Item | Status | Por que não entra |
|---|---|---|---|
| N1 | block-cut tree temporal | aberto | não há decomposição provada; B1/B2/B3 em $plans/01$ §8 |
| N2 | 2-conectividade temporal semântica | aberto | exige Menger temporal; caminhos vertex-disjoint com ordem |
| N3 | strong articulation (sentido SCC) | fora de escopo | objeto diferente; relevante só no regime periódico |
| N4 | streams periódicos/infinitos | fora de escopo | $D_ev$ quociente pode ter ciclos; exige outra teoria |
| N5 | tempo contínuo com intervalos | fora de escopo | eventos são pontos; semântica de intervalo não fixada |
| N6 | eventos ponderados/atribuídos | fora de escopo | $x_e$ não entra em corte; versão ponderada muda o min-cut |
| N7 | cortes aproximados com garantia | aberto | só há oráculo exato e aproximação conservadora sem taxa |
| N8 | estabilidade sob ruído de timestamp | aberto | §8; falta definição operacional |
| N9 | complexidade de dominadores de grupo | aberto | P2/T12; gargalo do corte de ator |
| N10 | relação com temporal-WL | outro documento | pertence à análise de expressividade, não às definições |
| N11 | deleção/janela que encolhe | aberto | o memo cobre inserção; deleção é pesquisa (P3) |
| N12 | US (universal por fonte) | definido, sem algoritmo | UT tem super-fonte; US exige quantificação por fonte |
| N13 | reversão temporal | não explorado | cortes "para trás" podem ser úteis, mas não foram definidos |
| N14 | caminhos vertex-disjoint vs event-disjoint | aberto | base para N2; a escolha muda o análogo de Menger |

**Regra de uso.** Se um experimento precisar de N1–N14, ele não pode rotular o
resultado como "corte temporal" sem antes definir o objeto. A ausência de
definição é uma decisão, não uma lacuna acidental.

---

## 10. Checklist e correções exigidas nos planos

### 10.1 Critérios de aceite deste memo

- [x] A1–A4 e B1–B2 definidos, com quantificadores explícitos.
- [x] $D_ev^s$ construído e Lemas 1–2 provados.
- [x] T1, T2, T5 e T6 com prova (esboço onde indicado).
- [x] T3 na versão precisa (ponte ⇒ evento; recíproca condicional).
- [x] T4 e o algoritmo por node-splitting.
- [x] R1–R10 cobrindo exemplos e não-exemplos das três noções.
- [x] R1–R10 verificados por código, com JSON e hash
      (`results/metrics/examples_R1_R10.json`, `scripts/01_verify_examples.py`).
- [x] Oráculo e versão por dominadores concordam em grafos aleatórios
      (`tests/test_dominators.py`, `scripts/02_random_checks.py`).
- [x] Redução T1 ao estático verificada contra networkx (`tests/test_biconnectivity.py`).
- [x] Cortes de ator exatos no DAG e aproximação conservadora sem falsos positivos
      (`tgbiconn/biconnectivity.py`); R1 mostra que a aproximação é estrita.
      Recall medido entre 0,76 e 0,79 em 200 streams
      (`scripts/04_approximation_error.py`).
- [x] Casos-limite (stream vazio, evento único, simultâneos, Δ=0, atores
      isolados) e invariâncias de deslocamento/renomeação
      (`tests/test_edge_cases.py`).
- [x] $κ$ conferido por força bruta em R1 ($κ=2$) e R3 ($κ=1$) e pela versão
      por fluxo em 40 streams aleatórios (`scripts/08_features_check.py`).
- [x] Features temporais de chegada, partida, dominância e criticalidade
      verificadas contra força bruta e exemplos do memo
      (`tgbiconn/features.py`, `tests/test_features.py`).
- [x] Varredura de alcançabilidade corrigida para chegada mais tardia (§7.1) e
      comparada com BFS no DAG em 200 streams aleatórios.
- [ ] Revisão do orientador registrada.


### 10.2 Próximo passo

$D_ev^s$, dominadores de uma fonte, cortes de evento/transição e as features
temporais estão fechados contra o oráculo e a força bruta. Os cortes de ator têm
versão exata no DAG e uma aproximação conservadora; falta medir a versão exata em
$N$ da ordem de $10^3$ e investigar dominadores de grupo. A ordem continua: o
oráculo é a referência, o algoritmo rápido é o objeto testado.
