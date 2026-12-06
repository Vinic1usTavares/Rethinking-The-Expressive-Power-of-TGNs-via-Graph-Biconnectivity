# Temporal Biconnectivity and the Expressive Power of Temporal Graph Networks

### Group Cuts, Temporal WL, and Distance-Augmented Refinement

**Research report extending Zhang et al. (2024), _Rethinking the Expressive Power of GNNs via Graph Biconnectivity_, to event streams.**

**Version:** 0.1 — local repository draft, 2026-11-28.
**Code base:** `tgbiconn/`, `dl/`, `scripts/`, `tests/`, `results/`.
**Verification status:** 360 tests pass (`pytest -q`, Python 3.12 environment with PyTorch). All numbers below are read from `results/metrics/` and `results/raw/` or reproduced by the commands in Appendix B.

---

## Nota de escopo e fidelidade ao código (leia antes das reivindicações)

Este documento foi escrito a partir da auditoria integral do repositório. A regra editorial é separar quatro categorias, marcadas em todo o texto:

| Marca | Significado |
|---|---|
| **[I]** | Implementado e exercitado por código no repositório. |
| **[V]** | Verificado por script, teste ou JSON versionado em `results/`. |
| **[P]** | Provado neste documento para o objeto formal especificado. |
| **[C]** | Conjectura, definição candidata ou problema aberto; **não** é resultado fechado. |
| **[D]** | Desenho proposto; **não** implementado no repositório. |

Três consequências importantes, que o texto respeita:

1. O teste de Weisfeiler–Lehman temporal implementado em `dl/temporal_wl.py` é o **T-WL** no espírito de Souza et al. (2022, §3.3), com a diferença declarada de que os eventos são dirigidos. O **T-GD-WL** (a variante com perfil de distância/dominância) é uma **especificação [D]**; suas primitivas de perfil existem em `tgbiconn/features.py`, mas o laço de refinamento com perfil não está implementado. Os teoremas sobre T-GD-WL são provas sobre o algoritmo especificado, não medições do código.
2. A arquitetura neural efetivamente treinada é `dl.models.ActorEventMLP`: **dois MLPs independentes sobre features causais**, sem passagem de mensagens, sem memória e sem atenção. A classe `dl.tgn.TemporalMessagePassing` existe, mas seu `forward` retorna um tensor de zeros; ela é um _stub_, não uma TGN funcional. A TGN com memória/atenção da §6.3 é um **desenho [D]**, não um resultado experimental.
3. **Nenhum dataset real foi baixado.** Os experimentos são sintéticos (S1, S2, S4, S5, S9). Não há predição de links em Wikipedia/Reddit/MOOC/Enron/UCI, nem estudo de ablação neural completo. As §7.9 e §7.10 declaram explicitamente o que não foi executado.

O valor científico do material está, portanto, em três pilares verificáveis: (i) uma formalização temporal de cortes com oráculo e algoritmos testados; (ii) um **contraexemplo verificado** de que o T-WL colide em um par com rótulos de biconectividade distintos; (iii) uma **prova de colisão da featurização causal** que explica, sem apelar a otimização, por que o baseline MLP falha na tarefa global S9.

---

## 1. Abstract

Temporal Graph Networks (TGNs) and temporal message-passing architectures are usually analysed through a temporal generalization of the Weisfeiler–Lehman (WL) test. That test refines colours from timestamped one-hop neighbourhoods; consequently, it is blind to properties that are defined by the *existence of alternative time-respecting paths*, such as temporal cut vertices, temporal cut events, and temporal block-cut structure. This report extends the static biconnectivity programme of Zhang et al. (2024) to finite event streams. We first formalize temporal biconnectivity on a stream \(\mathcal{G}=(\mathcal{V},\mathcal{E},\mathcal{T})\) with an explicit window \(W\) and maximum waiting time \(\Delta\): actor cuts (A1–A4), event cuts (B1), transition cuts (B2), the group-dominator characterization, and the multiplicity \(\kappa\). We then audit the repository's temporal WL and exhibit a **verified counterexample**: two disjoint temporal triangles and a temporal 6-cycle have identical T-WL colour multisets for every round \(0,\ldots,6\) (directed and undirected), identical corresponding node colours, and identical causal feature multisets, yet the first has no temporal cut vertex and the second has all six. This yields a formal impossibility for any T-WL-bounded architecture on the global temporal biconnectivity task. To repair the gap we specify **T-GD-WL\(^{\kappa}\)**, a temporal generalized-distance WL whose messages carry a causal profile \((\delta,\lambda,\eta,\mathsf{Dom},\mathsf{DomArc},\kappa)\), and prove that its pairwise form decides temporal cut vertices, cut events, and cut transitions whenever the profile is preserved; we also give a conditional block-cut theorem and a temporal 2-FWL upper bound. On the neural side we analyse the implemented `ActorEventMLP`, prove that its feature map collides on the S9 pair (hence exact graph-level accuracy on both graphs is impossible for *any* weights), and specify a TGN instantiation with memory, functional time encoding \(\Phi(\Delta t)\), and profile injection \(\psi_1(D_T),\psi_2(D_T)\). Empirically, the implemented baseline reaches 100% exact accuracy on a 10-graph overfit set (S1/S2/S4/S5), 80% on the pair-relative E1-pair split, and 0% on the global S9 split; the core library passes 360 tests, 3,084 randomized differential checks, 6,012 feature/\(\kappa\) checks, and 4,851 incremental-dominator checks. We close with an explicit list of what remains open: a temporal block-cut tree, distance-only expressivity, real benchmarks, and \(o(n^2)\) incremental profile maintenance.

---

## 2. Introduction

### 2.1 From static biconnectivity to causal bottlenecks

The expressive-power programme for graph neural networks began with the observation that message-passing networks are at most as powerful as the 1-dimensional Weisfeiler–Lehman test (Xu et al., 2019; Morris et al., 2019). Zhang et al. (2024) moved the frontier from *isomorphism* to *biconnectivity*: they showed that standard MPNNs cannot detect cut vertices and cut edges, proposed Generalized Distance WL (GD-WL) with shortest-path and resistance distances (SPD-WL and RD-WL), and proved that a graph transformer with distance-aware attention matches the corresponding WL test. The key conceptual move is that biconnectivity is not a local property: a vertex is a cut vertex because *every* path between some pair passes through it, which is a universal statement over paths.

Temporal graphs make this move harder in five ways.

1. **Reachability is directed and causal.** An event \((u,v,t)\) can be traversed from \(u\) to \(v\) at time \(t\); a time-respecting path must move forward in the total order \(\prec\) and respect a waiting bound \(\Delta\). Thus \(u\rightsquigarrow v\) does not imply \(v\rightsquigarrow u\).
2. **Reachability is not transitive.** In the repository's R10 example, \(u\rightsquigarrow v\) at time 5 and \(v\rightsquigarrow w\) at time 1, but \(u\rightsquigarrow w\) fails because the only \(v\to w\) event occurs before \(u\) arrives at \(v\). Any algorithm that composes actor-level reachability sets without carrying time is wrong.
3. **There is no undirected component count to increase.** The canonical expansion \(D_{ev}^{s}\) is a DAG; its strongly connected components are trivial. The static definition "removing \(v\) increases the number of connected components" has no direct temporal analogue.
4. **An actor is a group of events, not a vertex.** Removing an actor removes *all* events incident to it. The correct temporal analogue of a cut vertex is therefore a **group dominator** \(S_v\), not a node dominator. The group phenomenon is genuine: in R1 no single event is necessary, but the actor is; the multiplicity is \(\kappa=2\).
5. **The window matters and is not monotone.** For a fixed pair, growing the window can only destroy cuts (more alternative paths); globally, new pairs can create new cuts (R8a vs R8b). "Being a cut" is not a fixed attribute of an actor; it is relative to \((W,\Delta)\).

These five points are not cosmetic. They mean that a temporal biconnectivity theory cannot be a syntactic substitution of "path" for "time-respecting path"; it needs its own definitions, its own algorithms, and its own expressivity analysis.

### 2.2 Why temporal biconnectivity matters

A temporal cut vertex is a **causal bottleneck**: an actor whose removal destroys every time-respecting route between some source and target. In contact networks, such an actor can stop or delay an epidemic or an information cascade even when the static graph remains connected. In dynamic communication networks, a temporal cut event is a single interaction whose loss disconnects a source-destination pair for the rest of the window. In scheduled systems, a transition cut is a missed connection at a hub: the events still exist, but the continuation between an arrival and a departure is the only feasible one. These are exactly the objects that a local, timestamped 1-WL refinement cannot see, because they are defined by the *absence of alternatives*, not by the presence of a local pattern.

### 2.3 Contributions

* **C1 — Formal temporal biconnectivity [P/V].** We define actor cuts (A1–A4), event cuts (B1), and transition cuts (B2) on finite event streams, with the canonical event DAG \(D_{ev}^{s}\), the path-correspondence lemmas, the equivalence A1 \(\Leftrightarrow\) A2 \(\Leftrightarrow\) A3, the static reduction T1, the bridge/event relation T3, the transition/arc relation T4, the per-pair monotonicity and global non-monotonicity T5, and the group-cut theorem T6. The definitions are those of `docs/definitions.md`; the labels are produced by `tgbiconn/oracle.py` and cross-checked by `tgbiconn/dominators.py` and `tgbiconn/biconnectivity.py`.
* **C2 — The group-cut phenomenon [P/V].** We show that the temporal analogue of a cut vertex is a set dominator and that the multiplicity \(\kappa_v(s,w)\) (minimum number of incident events whose removal destroys the pair) separates "single-interaction bottleneck" (\(\kappa=1\)) from "actor-level bottleneck" (\(\kappa>1\)). R1 is the canonical \(\kappa=2\) example; `kappa_flow` verifies it by min-cut.
* **C3 — A verified T-WL counterexample [V].** We audit the implemented T-WL and prove that the S9 pair (two temporal triangles vs a temporal 6-cycle) collides for every round \(0,\ldots,6\), in both directed and undirected modes, with corresponding node colours equal, while the global actor-cut sets are \(\varnothing\) and \(\mathcal{V}\). This is a limitation theorem for T-WL-bounded architectures on the global task.
* **C4 — T-GD-WL\(^{\kappa}\) and its expressivity [P/D].** We specify a temporal generalized-distance WL with a causal profile and prove: (i) the pairwise form preserves cut status (Theorem 2); (ii) it separates the S9 pair (Corollary 2.1); (iii) a conditional block-cut theorem (Theorem 3); (iv) a temporal 2-FWL upper bound (Proposition 4). The profile primitives are implemented; the refinement loop is specified, not yet wired.
* **C5 — Neural analysis and instantiation [P/I/D].** We prove that the implemented `ActorEventMLP` cannot solve the S9 global task for *any* weights, because its actor-feature array is identical under the S9 bijection and its event-feature multiset is identical (Proposition 5). We then specify a TGN with memory, temporal attention, \(\Phi(\Delta t)\), and \(\psi_1(D_T),\psi_2(D_T)\), and prove a conditional equivalence theorem (Theorem 6) in the style of Xu et al. (2019). The current `dl/tgn.py` is a stub.
* **C6 — Empirical and complexity audit [V].** We report the synthetic results (E1-pair 80%, E1-global 20%, S9 global 0%), the core verification (360 tests, 3,084 random checks, 6,012 feature/\(\kappa\) checks, 4,851 incremental checks), the scale and incremental benchmarks, and a detailed complexity table. We also document what was *not* run: real datasets, TGN/TGAT/PINT baselines, proper ablations, and the neural T-GD-WL.

### 2.4 Related work

**Static expressivity and biconnectivity.** Xu et al. (2019) and Morris et al. (2019) established the 1-WL bound for MPNNs. Zhang et al. (2024) introduced biconnectivity as an expressivity target, defined GD-WL with SPD and resistance distance, and proved that Graphormer-GD matches GD-WL. The present report keeps their three-level problem setup but replaces the static path relation by a time-respecting one.

**Temporal GNNs.** TGN (Rossi et al., 2020) combines a per-actor memory with a message-passing update; TGAT (Xu et al., 2020) uses functional time encoding and local temporal attention; JODIE (Kumar et al., 2019) couples recurrent embeddings; DyRep (Trivedi et al., 2019) combines temporal point processes with representation learning; CAW-N (Wang et al., 2020) uses causal anonymous walks. PINT (Souza et al., 2022) is the closest to the present WL analysis: it is provably as powerful as a temporal WL, and the implementation in `dl/temporal_wl.py` follows its §3.3 with a declared directed-message adaptation. The bound we verify is for that T-WL; it applies to any architecture whose states are functions of T-WL colours. CAW-N's walk features can in principle exceed 1-WL, so we do not claim the bound for CAW-N without qualification.

**Temporal connectivity and dominators.** The event DAG and the dominator approach are standard in temporal reachability (Kempe–Kleinberg–Kumar; Wu et al.). Incremental dominators are studied by Ramalingam–Reps (1994) and Georgiadis et al. (2016). The group-dominator view is the temporal counterpart of the static cut-vertex/block-cut decomposition; the directed "strong bridge" literature (Italiano et al., 2010) is a different object and is explicitly out of scope (N3 in `docs/definitions.md`).

**Temporal betweenness.** Buß et al. (2020) define temporal betweenness as a fraction of optimal paths. It is a path-counting measure, not a necessity measure: every cut has positive betweenness, but high betweenness does not imply a cut (R6). The repository treats betweenness as an interpretability baseline, not as a definition.

---

## 3. Preliminaries and Temporal Graph Biconnectivity

### 3.1 Notation

A **temporal graph** is a triple \(\mathcal{G}=(\mathcal{V},\mathcal{E},\mathcal{T})\):

* \(\mathcal{V}\) is a finite set of **actors**;
* \(\mathcal{E}=\{e_1,\ldots,e_N\}\) is a finite set of **events** \(e=(u,v,t,x_e)\), with \(u,v\in\mathcal{V}\), \(u\neq v\), \(t\in\mathbb{R}\), and optional attributes \(x_e\in\mathbb{R}^d\);
* \(\mathcal{T}:\mathcal{E}\to\mathbb{R}\) is the time projection, \(\mathcal{T}(e)=t\).

The implementation (`tgbiconn/temporal_graph.py`) realizes this as `Event(u, v, t, eid)` and `EventStream`. Events are sorted by \((t,\mathrm{eid})\), and the total order is

\[
e\prec f \iff (\mathcal{T}(e),\mathrm{eid}(e))<(\mathcal{T}(f),\mathrm{eid}(f)).
\]

The tie-break by `eid` is part of the instance: simultaneous events are ordered, and a continuation at the same timestamp is allowed only in that order. Self-loops are rejected; multiple events with the same \((u,v,t)\) are allowed and distinguished by `eid`. A window is \(W=[t_0,t_1]\), and \(\mathcal{G}|_W\) is the subgraph induced by events with \(t\in W\). The maximum waiting time is \(\Delta\in[0,\infty]\).

**Table 1. Notation used throughout.**

| Symbol | Meaning | Code object |
|---|---|---|
| \(\mathcal{V},\mathcal{E},N\) | actors, events, \(N=\lvert\mathcal{E}\rvert\) | `EventStream.num_actors`, `len(stream)` |
| \(W=[t_0,t_1]\) | temporal window | `EventStream.window` |
| \(\Delta\) | maximum waiting time | `delta` argument |
| \(e\prec f\) | total order by \((t,\mathrm{eid})\) | `EventStream` sort |
| \(S_v\) | events incident to actor \(v\) | `_incident` |
| \(D_{ev}^{s}\) | event DAG rooted at source \(s\) | `dominators.build_dag` |
| \(r_s,\omega_w\) | artificial source root and target sink | `Dag.root`, `Dag.omega_node` |
| \(T_s\) | dominator tree of \(D_{ev}^{s}\) | `immediate_dominators` |
| \(\mathrm{idom}_s(x)\) | immediate dominator of \(x\) in \(T_s\) | `idom` array |
| \(\kappa_v(s,w)\) | group-cut multiplicity | `oracle.kappa`, `features.kappa_flow` |
| \(\chi_{\mathcal{G}}^{(l)}(v)\) | T-WL colour after \(l\) rounds | `temporal_wl.wl_colors` |

### 3.2 Time-respecting paths and reachability

A **time-respecting path** is a sequence \(P=(e_1,\ldots,e_k)\), \(k\ge 1\), such that

1. \(\mathrm{head}(e_i)=\mathrm{tail}(e_{i+1})\) for \(i<k\);
2. \(e_i\prec e_{i+1}\) for \(i<k\);
3. \(\mathcal{T}(e_{i+1})-\mathcal{T}(e_i)\le\Delta\) for \(i<k\);
4. \(t_0\le\mathcal{T}(e_i)\le t_1\) for all \(i\).

The path starts at \(\mathrm{tail}(e_1)\) and ends at \(\mathrm{head}(e_k)\). We write \(s\rightsquigarrow_W^{\Delta}w\) if such a path exists, and

\[
R_W^{\Delta}(\mathcal{G})=\{(s,w)\in\mathcal{V}\times\mathcal{V}:s\rightsquigarrow_W^{\Delta}w\}.
\]

The empty path gives the reflexive convention \(s\rightsquigarrow s\). The relation is **not symmetric** in general (R7: a directed temporal cycle) and **not transitive** in general (R10: \(u\to v\) at 5, \(v\to w\) at 1). These two facts are the reason why a temporal biconnectivity theory cannot reuse the static component-count definition.

**Example 1 (R10, non-transitivity).** Events \(u\to v@5\) and \(v\to w@1\), \(W=[0,10]\), \(\Delta=\infty\). Then \(u\rightsquigarrow v\) and \(v\rightsquigarrow w\), but \(u\rightsquigarrow w\) fails because the only \(v\to w\) event precedes \(u\)'s arrival at \(v\). Any implementation that closes \(R\) transitively is wrong; `tests/test_reachability.py` and `tests/test_examples.py` enforce this.

### 3.3 The canonical event DAG

Fix a source \(s\in\mathcal{V}\). The **event DAG** \(D_{ev}^{s}=(N_s,A_s)\) has

* nodes \(N_s=\mathcal{E}\cup\{r_s\}\cup\{\omega_w:w\in\mathcal{V}\}\);
* arcs
  1. \(r_s\to e\) for every \(e\) with \(\mathrm{tail}(e)=s\);
  2. \(e_i\to e_j\) if \(\mathrm{head}(e_i)=\mathrm{tail}(e_j)\), \(e_i\prec e_j\), and \(\mathcal{T}(e_j)-\mathcal{T}(e_i)\le\Delta\);
  3. \(e\to\omega_w\) if \(\mathrm{head}(e)=w\).

The DAG is acyclic because every non-artificial arc advances in the strict order \(\prec\). The implementation also subdivides every continuation arc \(e_i\to e_j\) with an intermediate node \(n_{ij}\), so that transition cuts become node dominators; this is `dominators.build_dag`.

**Lemma 1 (path correspondence) [P].** For all \(s,w\in\mathcal{V}\) with \(s\neq w\),

\[
s\rightsquigarrow_W^{\Delta}w
\iff
\omega_w \text{ is reachable from } r_s \text{ in } D_{ev}^{s}.
\]

*Proof.* Given a path \(e_1,\ldots,e_k\) from \(s\) to \(w\), the arcs \(r_s\to e_1\), \(e_i\to e_{i+1}\), and \(e_k\to\omega_w\) exist by construction. Conversely, a path \(r_s\to e_1\to\cdots\to e_k\to\omega_w\) uses only continuation arcs between events, so \(e_1,\ldots,e_k\) satisfy the time-respecting conditions, with \(\mathrm{tail}(e_1)=s\) and \(\mathrm{head}(e_k)=w\). \(\square\)

**Lemma 2 (removal correspondence) [P].** Under the correspondence of Lemma 1:

| Operation in \(\mathcal{G}\) | Operation in \(D_{ev}^{s}\) |
|---|---|
| \(\mathcal{G}-e\) | remove node \(e\) |
| \(\mathcal{G}-v\) | remove the set \(S_v\) |
| \(\mathcal{G}-a\) | remove arc \(a\) |

*Proof.* Each event is a node; a path uses an event incident to \(v\) iff it uses a node of \(S_v\); a transition is an arc. \(\square\)

Lemma 2 is the bridge between temporal cuts and dominators. Event cuts become node dominators; transition cuts become arc dominators (implemented by node splitting); actor cuts become **group dominators**, which is the central difficulty.

**Why not contract an actor? [P/C].** If all nodes of \(S_v\) were contracted into a single node, a temporal cycle \(v\to a\to b\to v\) with increasing times would become the cycle \(v\to a\to b\to v\) in the DAG. Any contraction that preserves acyclicity must remove an arc and loses reachability. The correct formulation is therefore a set dominator (T6), not a node dominator. The repository treats T6 as a proof sketch; the counterexample is structural and does not depend on the implementation.

### 3.4 Temporal cuts

**Definition A1 (actor cut).** An actor \(v\in\mathcal{V}\) is a **temporal cut vertex** (actor cut) in \(\mathcal{G}\) relative to \((W,\Delta)\) if there exist \(s,w\in\mathcal{V}\setminus\{v\}\), \(s\neq w\), such that

\[
s\rightsquigarrow_W^{\Delta}w \text{ in } \mathcal{G},
\qquad
s\rightsquigarrow_W^{\Delta}w \text{ fails in } \mathcal{G}-v.
\]

The exclusion \(s,w\neq v\) is essential: without it, every actor with an incident event would be a cut for pairs that have it as an endpoint. The static cut vertex is also defined by pairs that do not contain it.

**Definition A2 (pair certificate).** \(v\) is an actor cut for the pair \((s,w)\) if \(v\notin\{s,w\}\), \(s\neq w\), \(s\rightsquigarrow w\) in \(\mathcal{G}\), and **every** time-respecting path from \(s\) to \(w\) uses at least one event incident to \(v\).

**Proposition 1 (A1 \(\Leftrightarrow\) A2) [P].** A1 holds for \(v\) iff there exists a pair \((s,w)\) for which A2 holds.

*Proof.* (⇒) If removing \(v\) destroys \(s\rightsquigarrow w\), no path avoids \(S_v\); hence every path uses \(S_v\). (⇐) If every path uses \(S_v\), removing \(S_v\) removes all paths. \(\square\)

**Definition A3 (group dominator).** In \(D_{ev}^{s}\), \(S_v\) **dominates** \(\omega_w\) if every path from \(r_s\) to \(\omega_w\) contains at least one node of \(S_v\).

**Proposition 2 (A2 \(\Leftrightarrow\) A3) [P].** A2 holds for \((s,w)\) iff \(S_v\) dominates \(\omega_w\) in \(D_{ev}^{s}\).

*Proof.* By Lemma 1, paths \(r_s\to\omega_w\) correspond to temporal paths \(s\to w\); by Lemma 2, using an event of \(S_v\) is using a node of \(S_v\). \(\square\)

Propositions 1 and 2 are the two halves of memo **T2** (`docs/definitions.md` §T2).

A3 is a **set dominator**, not a node dominator. This is the conceptual core of the temporal theory: the temporal analogue of a cut vertex is a group cut.

**Definition A4 (multiplicity).** For \(v\notin\{s,w\}\) with \(s\rightsquigarrow_W^{\Delta}w\), the **multiplicity** of \(v\) in \((s,w)\) is

\[
\kappa_v(s,w)=\min\{|A|:A\subseteq S_v,\ \text{every path }s\to w\text{ uses }A\},
\]

with \(\kappa_v(s,w)=\infty\) if \(s\rightsquigarrow w\) fails or no subset of \(S_v\) separates the pair. Equivalently, \(\kappa_v(s,w)\) is the minimum number of incident events of \(v\) whose removal destroys \(s\rightsquigarrow w\).

Consequences:

* \(v\) is an actor cut for \((s,w)\) iff \(\kappa_v(s,w)<\infty\);
* \(\kappa_v(s,w)=1\) iff some event incident to \(v\) is an event cut for \((s,w)\); the conservative event-based approximation is exact in this case;
* \(\kappa_v(s,w)>1\) means the cut is **genuinely a group cut**: no single event suffices. R1 has \(\kappa=2\).

The implementation computes \(\kappa\) in two independent ways: `oracle.kappa` by brute-force subset removal, and `features.kappa_flow`/`kappa_table` by a min-cut reduction with capacities \(1\) on \(S_v\) and \(K+1\) on the other event nodes, where \(K=|S_v|\). `scripts/08_features_check.py` compares them on 5,460 cases with zero failures.

**Definition B1 (event cut).** An event \(e\in\mathcal{E}\) is a **temporal cut event** in \((W,\Delta)\) if there exist \(s,w\in\mathcal{V}\), \(s\neq w\), with \(s\rightsquigarrow_W^{\Delta}w\) in \(\mathcal{G}\) and \(s\rightsquigarrow_W^{\Delta}w\) false in \(\mathcal{G}-e\).

There is no exclusion of \(s\) or \(w\) relative to the endpoints of \(e\): an event is an interaction, and the correct static analogue is a **bridge**, not a cut vertex. In \(D_{ev}\), \(e\) is a node; the removal is a node removal, but the meaning is an edge removal. A cut is **trivial by pair degree** if the witness pair has a source with a single outgoing event or a target with a single incoming event; the set of cuts does not change, and the label is reported separately (`trivial` in `oracle.trivial_event_cuts`).

**Definition B2 (transition cut).** Let \(a=(e_i,e_j)\) be a **continuation arc**, i.e. \(\mathrm{head}(e_i)=\mathrm{tail}(e_j)\). Then \(a\) is a **temporal transition cut** if there exist \(s,w\in\mathcal{V}\), \(s\neq w\), with \(s\rightsquigarrow_W^{\Delta}w\) in \(\mathcal{G}\) and every path from \(r_s\) to \(\omega_w\) uses \(a\).

Only continuation arcs enter the definition; the artificial arcs \(r_s\to e\) and \(e\to\omega_w\) are source/sink artefacts. The terminology "bridge" in directed graphs is ambiguous: *strong bridge* in the Italiano et al. sense means a removal that increases the number of strongly connected components. The object here is weaker and more specific: an arc that lies on **all** paths from a source to a target. The repository calls it a **reachability cut arc**, never a strong bridge.

**Global quantifiers.** Fix \(v\). There are four readings, and they are not equivalent:

| ID | Name | Quantifier | Note |
|---|---|---|---|
| E | existential (primary) | \(\exists s\,\exists w\) | reduces to the static cut vertex (T1) |
| S | source-relative | \(\exists w\) for a fixed \(s\) | natural for dominators |
| US | universal by source | \(\forall s\,\exists w_s\) | stronger than E; the target may depend on \(s\) |
| UT | universal by target | \(\exists w\,\forall s\) | stronger than E; fixed target, all sources |

The primary notion is E. UT is computable with a super-source; US requires per-source quantification and suffers from vacuity (an isolated source kills it for every \(v\)). `docs/definitions.md` §3.7 records the correction to the plans: a global super-source computes UT, not US.

### 3.5 The static/temporal correspondence

**Theorem T1 (static reduction, actor level) [P/V].** Let \(G=(\mathcal{V},E_G)\) be a connected undirected graph with \(\lvert\mathcal{V}\rvert=n\ge 3\). Construct \(\mathcal{G}^{\star}\) with the same actors and, for every edge \(\{u,v\}\in E_G\) and every \(t\in\{1,\ldots,n\}\), the events \((u,v,t)\) and \((v,u,t)\). Take \(\Delta=\infty\) and \(W=[1,n]\). Then, for every \(v\in\mathcal{V}\),

\[
v \text{ is a cut vertex of } G
\iff
v \text{ is a temporal actor cut in } \mathcal{G}^{\star}.
\]

*Proof.* (⇒) If \(v\) is a cut vertex, there are \(s,w\) in different components of \(G-v\); since \(n\ge 3\), choose \(s,w\neq v\). Every temporal path from \(s\) to \(w\) projects to a static walk, which passes through \(v\); hence it uses an event incident to \(v\). Removing \(v\) destroys \(s\rightsquigarrow w\). (⇐) If \(v\) is not a cut vertex, \(G-v\) is connected. For any \(s,w\neq v\), there is a simple path in \(G-v\) with at most \(n-1\) edges. Since every edge has events at all times \(1,\ldots,n\), traverse the path in increasing time order, using at most \(n-1\) events. The result is a time-respecting path in \(\mathcal{G}^{\star}-v\); hence \(v\) does not separate \(s\) from \(w\). \(\square\)

The finite grid \(\{1,\ldots,n\}\) suffices; continuous time is not needed. The (⇒) direction does not use "all edges at all times": it holds for any temporalization in which the separated pair is temporally reachable. The (⇐) direction needs the thickness to realize the alternative path. Thus static cuts are contained in temporal cuts (when the separated pair is reachable), and equality is the degenerate case of T1. T1 is verified against `networkx.articulation_points` on 100 random static graphs (`results/metrics/random_checks.json`, `t1_vs_articulation_points: 100, failed: 0`).

**Theorem T3 (event vs bridge) [P/V].** Let \(G_t\) be a fine temporalization of \(G\) (exactly one event per edge, direction chosen).

1. If \(\{u,v\}\) is a bridge of \(G\), the corresponding event is an event cut in \(G_t\), for the pair \((u,v)\) or \((v,u)\), according to the direction.
2. The converse fails: R5 has an event cut whose edge is not a bridge.
3. The converse holds under the additional condition that **no** alternative path in \(G-\{u,v\}\) is realizable as a time-respecting path.

*Proof.* (1) is §3.5; (2) is R5: \(\{s,a\}\) belongs to the cycle \(s-a-w-b-s\), but \(e_1=s\to a\) is a cut because the only alternative path \(s\to b\to w\) is temporally impossible (\(b\to w\) occurs before \(s\to b\)). (3) is the definition of a cut applied to \(G-e\): if a temporal alternative exists, \(e\) is not a cut; if none exists, it is. \(\square\)

**Theorem T4 (transition = reachability cut arc) [P/V].** In \(D_{ev}^{s}\), a continuation arc \(a\) is a transition cut iff there exist \(w\neq s\) with \(\omega_w\) reachable from \(r_s\) and \(a\) on every path \(r_s\to\omega_w\). Removing \(a\) corresponds to forbidding the continuation at the actor \(\mathrm{tail}(e_j)=\mathrm{head}(e_i)\) between the arrival \(e_i\) and the departure \(e_j\), keeping both events.

*Proof.* The first part is the definition of a reachability cut arc. The second is the reading of the arc in the DAG: \(e_i\to e_j\) exists exactly when the head of \(e_i\) is the tail of \(e_j\) and the wait is valid; removing it removes that continuation without removing the events. \(\square\)

The implementation uses node splitting: each continuation arc \((e_i,e_j)\) becomes \(e_i\to n_a\to e_j\), and \(n_a\) is a transition cut iff it is a proper ancestor of some \(\omega_w\) in the dominator tree. The cost is \(O(N+M)\) per source after the transformation.

**Theorem T5 (monotonicity) [P/V].**

(a) **Per pair.** Fix \(s,w,v\) with \(v\notin\{s,w\}\) and \(s\rightsquigarrow w\) in \(W_1\). If \(v\) is not a cut for \((s,w)\) in \(W_1\), then \(v\) is not a cut for \((s,w)\) in any \(W_2\supseteq W_1\) (and the same holds when \(\Delta\) grows).

(b) **Global non-monotonicity.** The set of actor cuts over all pairs is not monotone under window growth: cuts can disappear and appear.

*Proof.* (a) If \(v\) is not a cut, there is a path \(s\to w\) in \(\mathcal{G}|_{W_1}-v\); the same path exists in \(\mathcal{G}|_{W_2}-v\). (b) Disappearance: R8a (in \(W_1\), \(a\) is the only route; in \(W_2\), a new route through \(b\) bypasses \(a\)). Appearance: R8b (in \(W_1\), the pair \((s,x)\) is not reachable; in \(W_2\), the only route is through \(a\), which becomes a cut). \(\square\)

**Corollary (monotonicity of \(\kappa\)) [P].** For a fixed pair \((s,w)\), \(\kappa_v(s,w)\) is monotone non-decreasing under window growth: adding paths adds constraints, so any hitting set for the larger path set is a hitting set for the smaller one, and the minimum can only increase. The cut indicator \([\kappa<\infty]\) is therefore monotone non-increasing for a fixed pair. This is the quantitative counterpart of T5(a).

**Theorem T6 (group cut) [P/C].** There is no contraction of all occurrences of an actor into a single DAG node that preserves both temporal reachability and acyclicity.

*Proof sketch.* Consider the temporal cycle \(v\to a\to b\to v\) with increasing times. In \(D_{ev}\), it is a path, not a cycle. Contracting the nodes of \(S_v\) (which include \(v\to a\) and \(b\to v\)) into one node creates the cycle \(v\to a\to b\to v\). Any contraction that avoids the cycle must remove an arc and loses reachability. \(\square\)

The repository marks T6 as a proof sketch, not a closed theorem. The operational consequence is nevertheless verified: the exact actor cut is computed by set removal (`biconnectivity.exact_actor_cuts`) or by the min-cut \(\kappa\) (`features.kappa_flow`), not by node dominators. The conservative approximation (`biconnectivity.conservative_actor_cuts`) uses event cuts and is a strict subset; its recall is 0.76–0.79 on 200 random streams, and R1 is the canonical miss.

### 3.6 Temporal biconnectivity: the missing decomposition

The static theory has a second half: biconnected components and the block-cut tree. The repository **deliberately does not define** a temporal block-cut tree. `docs/definitions.md` §9 lists it as N1 (open), 2-connectivity as N2 (open), and the vertex-disjoint vs event-disjoint Menger choice as N14 (open). This is a decision, not an accidental gap: the naive definitions do not obviously form a tree, and the directed temporal Menger theorem is nontrivial.

For completeness, and to make the expressivity target precise, we record the three candidate definitions from `plans/01_fundamentacao_teorica.md` §8.

**Definition 3.1 (temporal block, vertex version — candidate [C]).** For a reachable pair \((u,w)\), let \(\mathcal{P}_W^{\Delta}(u,w)\) be the set of time-respecting paths. The **temporal block** of \((u,w)\) is

\[
B_T(u,w)=\{e\in\mathcal{E}:\exists P\in\mathcal{P}_W^{\Delta}(u,w),\ e\in P\}.
\]

A **temporal block-cut vertex** is an actor \(v\) that is a temporal cut vertex for some pair \((u,w)\) with \(B_T(u,w)\neq\varnothing\). The **temporal block-cut graph** \(\mathfrak{B}_T^{V}(\mathcal{G})\) is the bipartite graph whose left side is the set of temporal cut vertices, whose right side is the set of maximal temporal blocks, with an edge \(v\)–\(B\) if \(v\) is incident to an event of \(B\).

**Definition 3.2 (temporal block, edge version — candidate [C]).** Replace events by **interactions** (pairs of consecutive events at the same actor) in Definition 3.1; the resulting blocks are \(BCC_T^{E}(\mathcal{G})\), and the bipartite graph is \(\mathfrak{B}_T^{E}(\mathcal{G})\).

**Definition 3.3 (temporal block-cut tree — candidate [C]).** If \(\mathfrak{B}_T^{V}(\mathcal{G})\) (resp. \(\mathfrak{B}_T^{E}(\mathcal{G})\)) is a tree, call it the **temporal block-cut tree**. Whether it is a tree in general, and whether it is unique, is open (N1).

The closest implemented object is the **criticality tree**: for a fixed source \(s\), the dominator tree \(T_s\) of \(D_{ev}^{s}\) (`dominators.immediate_dominators`). It is a tree, and its proper ancestors of the sinks \(\omega_w\) are exactly the event and transition cuts for source \(s\) (`dominators.source_cuts`). It is not a decomposition into biconnected components, but it is the structure the code actually computes, and it is the object that supports the feature `dominance_features` and the criticality scores.

**Why the naive decomposition is not obviously a tree [C].** In an undirected static graph, two maximal biconnected components share at most one cut vertex, which is what makes the block-cut graph a tree. In a temporal graph, two maximal temporal blocks can share a *set* of actors or events, and the sharing relation need not be acyclic. The group-cut phenomenon (T6) is the obstruction: an actor is a set of events, not a vertex, so "sharing an actor" is not a single-point intersection. A counterexample to uniqueness would itself be a publishable result; the repository does not claim one.

### 3.7 The three expressivity problems

Following Zhang et al. (2024), we distinguish three levels of difficulty.

**Problem P1 (global biconnectivity).** Given \(\mathcal{G},W,\Delta\), decide whether \(\mathcal{G}\) is **temporally biconnected**, i.e. whether the actor-cut set and the event-cut set are both empty. This is a graph-level Boolean.

**Problem P2 (node/edge-level identification).** Given \(\mathcal{G},W,\Delta\), output the indicator vector
\[
\mathbf{1}_{\mathrm{cut}}:\mathcal{V}\cup\mathcal{E}\to\{0,1\},
\]
with \(\mathbf{1}_{\mathrm{cut}}(v)=1\) iff \(v\) is an actor cut (A1) and \(\mathbf{1}_{\mathrm{cut}}(e)=1\) iff \(e\) is an event cut (B1). The transition version is analogous on continuation arcs.

**Problem P3 (block-cut distinction).** Given two temporal graphs \(\mathcal{G}_1,\mathcal{G}_2\), decide whether their temporal block-cut structures (Definitions 3.1–3.3) are isomorphic. This is the temporal analogue of the third level in Zhang et al. (2024); in this repository it is **conditional**, because the structure itself is open.

The empirical tasks in §7 instantiate P1 (E1-global, S9) and P2 (E1-pair). P3 is not instantiated; the paper states the conditional theorem and leaves the definition open.

---

## 4. Limitations of Existing Temporal GNNs

### 4.1 The implemented temporal WL

The repository's temporal WL is `dl/temporal_wl.py`. It follows the colour-refinement rule of Souza et al. (2022, §3.3), with one declared difference: the paper treats interactions as undirected, while the implementation gives each event a direction and includes `in`/`out` in the message. The undirected reading is available with `directed=False`.

**Definition 4.1 (initial colours).** For an optional source \(s\) and target \(t\),

\[
\chi_{\mathcal{G}}^{(0)}(v)
=
\operatorname{hash}\!\left(\texttt{"node"},\left(\mathbf{1}[v=s],\mathbf{1}[v=t]\right)\right).
\]

Without source/target, every actor starts with the same colour. This is the setting used for the graph-level counterexample.

**Definition 4.2 (refinement).** For \(l\ge 1\),

\[
\chi_{\mathcal{G}}^{(l)}(v)
=
\operatorname{hash}\!\left(
\chi_{\mathcal{G}}^{(l-1)}(v),
\left\{\!\!\left\{
\left(\chi_{\mathcal{G}}^{(l-1)}(u),\ \mathrm{round}(\mathcal{T}(e),6),\ \mathrm{dir}(e,v)\right)
:e\in S_v,\ u=\mathrm{other}(e,v)
\right\}\!\!\right\}
\right),
\]

where \(\mathrm{dir}(e,v)\in\{\texttt{in},\texttt{out}\}\) in directed mode and \(\mathrm{dir}(e,v)=\texttt{edge}\) in undirected mode, and \(\mathrm{other}(e,v)\) is the endpoint of \(e\) different from \(v\). The multiset is sorted before hashing, so the update is permutation-invariant. The hash is BLAKE2b truncated to 8 bytes (`_digest`), which is treated as injective in the analysis; collisions are ignored, as usual in WL arguments.

The loop `wl_colors` iterates until the colour tuple is unchanged or until a fixed number of rounds; `wl_signature` returns the sorted tuple of colours, which is the graph-level invariant.

**Properties of the implementation [V].**

1. **Relabelling invariance.** Renaming actors permutes the colours but preserves the signature (`test_relabeling_preserves_signature`).
2. **Timestamp order matters.** The same two events with reversed timestamps have different signatures (`test_timestamp_order_matters`).
3. **Direction matters.** A forward chain and an inward chain have different directed signatures but the same undirected signature (`test_directed_and_undirected_differ`).
4. **`eid` is invisible by default.** Two streams that differ only in the `eid` order of simultaneous events collide; `include_eid=True` separates them (`test_eid_tie_break_is_invisible_by_default`). This is a real expressivity gap relative to the oracle, which uses `eid` to break ties.
5. **Absolute timestamps.** The message uses \(\mathrm{round}(\mathcal{T}(e),6)\), not a time difference. Shifting all timestamps changes the colour strings; only the induced partition is translation-invariant. The repository does not test time-shift invariance for the WL (it tests it for the core labels in `tests/test_edge_cases.py`). This is a caveat for using the WL as a canonical invariant.

The update is a **1-WL** update on the temporal incidence structure: after \(l\) rounds, the colour of \(v\) depends only on the depth-\(l\) timestamped unfolding around \(v\). It cannot count cycles, and it cannot express a universal statement over paths. That is the root of the limitation.

### 4.2 Which architectures are T-WL-bounded?

The following table separates what is proved in the literature, what is implemented, and what is only discussed. We do **not** claim measurements for architectures that are not in the repository.

| Architecture | Aggregation | Relation to T-WL | Status in this repo |
|---|---|---|---|
| TGN (Rossi et al., 2020) | per-actor memory + local message passing | at most T-WL under the standard local-MPNN abstraction | not implemented |
| TGAT (Xu et al., 2020) | local temporal attention + functional time encoding | at most T-WL | not implemented |
| JODIE (Kumar et al., 2019) | coupled recurrent embeddings | at most T-WL | not implemented |
| DyRep (Trivedi et al., 2019) | temporal point process + local representation | at most T-WL | not implemented |
| PINT (Souza et al., 2022) | temporal WL-style refinement | exactly T-WL (by the paper) | not implemented; the T-WL rule is reimplemented in `dl/temporal_wl.py` |
| CAW-N (Wang et al., 2020) | causal anonymous walks | may exceed 1-WL; not covered by the bound without qualification | not implemented |
| `ActorEventMLP` (this repo) | no message passing; per-node/per-event MLP on causal features | at most the feature partition; not a WL architecture | **implemented and trained** |

The logical chain used in this report is therefore:

\[
\text{T-WL-bounded architecture}
\;\subseteq\;
\text{functions of T-WL colours}
\;\subseteq\;
\text{functions invariant under the S9 pair},
\]

so the S9 collision applies to any architecture in the first class. We do not assert the bound for CAW-N, whose walk features are a different mechanism. We also do not assert that the implemented `ActorEventMLP` is T-WL-bounded; it is weaker in a different way (it has no aggregation at all), and Proposition 5 gives a direct collision for it.

### 4.3 The S9 counterexample

The counterexample is the temporal version of the static pair "two disjoint triangles vs a 6-cycle", which is the canonical 1-WL collision: both graphs are 2-regular on six vertices, so 1-WL cannot distinguish them, yet one is disconnected and the other is a cycle. The temporal construction is in `tgbiconn/synthetic.py` (`COUNTEREXAMPLE_TRIANGLES`, `COUNTEREXAMPLE_CYCLE`, `t_counterexample`) and `dl/counterexample.py`.

**Construction 4.1 (S9, undirected reading).** Let

\[
\begin{aligned}
E_{\triangle}
&=\{(u_1,v_1,3),(u_1,w_1,2),(v_1,w_1,1),\\
&\quad\;(u_2,v_2,3),(u_2,w_2,2),(v_2,w_2,1)\},\\
E_{\mathrm{cyc}}
&=\{(u_1',w_1',2),(w_1',v_1',1),(v_1',u_2',3),\\
&\quad\;(u_2',w_2',2),(w_2',v_2',1),(v_2',u_1',3)\}.
\end{aligned}
\]

Each triple \((a,b,t)\) is an undirected interaction at time \(t\); the implementation `dl.counterexample` stores it as one event and traverses it in either direction, with the strict-time rule \(t_{\text{next}}>t_{\text{current}}\). The directed synthetic version `tgbiconn.synthetic.t_counterexample` stores both directions at the same timestamp, using `eid` to break the tie.

```
G_triangles (two components)                  G_cycle (one component)

      u1                            v1              u1' ----2---- w1'
       \  3                       1 /                |             |
        \                          /                 3             1
         2\                      /2                  |             |
           \                    /                    v1' ----3---- u2'
            w1 ---------------                        |             |
                                                     2             1
      u2                            v2               |             |
       \  3                       1 /               w2' ----3---- v2'
        \                          /
         2\                      /2
           \                    /
            w2 ---------------
```

The actor bijection used by `dl.counterexample.BIJECTION` is

\[
\varphi=\{u_1\mapsto u_1',\ v_1\mapsto v_1',\ w_1\mapsto w_1',\
u_2\mapsto u_2',\ v_2\mapsto v_2',\ w_2\mapsto w_2'\},
\]

i.e. `{0:0, 1:2, 2:1, 3:3, 4:5, 5:4}` in the integer encoding.

**Theorem 1 (T-WL collision on S9) [V].** Let \(\mathcal{G}_{\triangle}\) and \(\mathcal{G}_{\mathrm{cyc}}\) be the two S9 graphs. For every \(l\in\{0,1,\ldots,6\}\),

\[
\mathsf{WL}\text{-}\mathsf{sig}(\mathcal{G}_{\triangle},l)
=
\mathsf{WL}\text{-}\mathsf{sig}(\mathcal{G}_{\mathrm{cyc}},l)
\]

in both directed and undirected modes, and the corresponding node colours agree:

\[
\chi^{(l)}_{\mathcal{G}_{\triangle}}(v)
=
\chi^{(l)}_{\mathcal{G}_{\mathrm{cyc}}}(\varphi(v))
\qquad\text{for all }v\in\mathcal{V}.
\]

Nevertheless, the global actor-cut sets differ:

\[
\mathrm{Cut}^{\mathrm{actor}}(\mathcal{G}_{\triangle})=\varnothing,
\qquad
\mathrm{Cut}^{\mathrm{actor}}(\mathcal{G}_{\mathrm{cyc}})=\mathcal{V}.
\]

*Proof.* The colour equality is a finite computation: `dl.temporal_wl.wl_colors` with `rounds=6`, compared under `BIJECTION`, and `wl_signature` for each round \(0,\ldots,6\). It is reproduced by `scripts/12_wl_counterexample.py` and `tests/test_counterexample.py::test_wl_collides_on_paper_construction`, and stored in `results/metrics/wl_counterexample.json` (`wl_same: true`, all six `node_colors_match: true`). The cut labels are computed by the removal oracle `oracle.actor_cuts` / `counterexample.global_cuts`; the same JSON records `two_triangles.actor_cuts: []` and `six_cycle.actor_cuts: [u1p, w1p, v1p, u2p, w2p, v2p]`. The structural reason is that both graphs are 2-regular on six vertices and the timestamps are assigned so that every actor sees the same multiset of timestamped neighbour colours at every depth: the two triangles are locally indistinguishable from the 6-cycle, and 1-WL cannot count the global cycle. \(\square\)

The directed synthetic S9 used in E1-global has 12 events (both directions per undirected edge). We verified separately that the directed T-WL also collides on that version for rounds \(0,\ldots,6\), with the same node-colour matching under \(\varphi\); the global actor labels are again \(\varnothing\) vs \(\mathcal{V}\). The event labels differ as well: the directed triangles have 6 event cuts (the three forward edges of each triangle, the reverse direction being redundant with a two-step forward route), while the directed 6-cycle has all 12. This is consistent with the undirected report, where both have all 6 event cuts because the report uses one event per edge.

**Corollary 1.1 (impossibility for T-WL-bounded architectures) [P/V].** Any architecture whose graph-level output is a function of the T-WL colour multiset (or of the corresponding stable partition) cannot decide P1 on the S9 pair: it must assign the same output to both graphs, while the correct outputs are "no actor cut" and "all actors are cuts". This includes TGN, TGAT, JODIE, DyRep, and PINT under the standard local-message-passing abstraction, and any GNN whose features are T-WL-invariant. The bound does not apply to architectures that use non-WL global information (e.g., the full edge list, spectral invariants, or explicit cut oracles).

The corollary is a statement about the *global* task P1. It does **not** say that T-WL cannot solve the pair-relative task P2 on all inputs; the random search in §4.5 found no structural collision for the pair-relative task on distinct timestamps. The distinction is important and is recorded in `plans/01_fundamentacao_teorica.md` §6.2 and `plans/04_dados_e_experimentos.md` §1.7.

### 4.4 A methodological negative result: S1 vs S2 is not a counterexample

The first attempt at a counterexample compared the `T-Hourglass` family (S1) with the `T-Cycle` family (S2). The intuition was that the hourglass has an actor cut (the bridge actor \(b\)) and the cycle does not, while the local neighbourhoods might look alike. The generator, however, always produces different sizes: S1 has an extra bridge actor \(b\), and the two families differ in \(n\) and \(m\) for every parameter pair in the grid \(\{1,2,3\}^2\). The WL search (`scripts/11_wl_search.py`, part A) reports 45 comparisons (9 parameter pairs \(\times\) 5 rounds), **zero** pairs with equal \((n,m)\), and **zero** valid hits. The note in the JSON is explicit: "S1 e S2 diferem em n e m em toda a grade; a comparação 1:1 não testa o C1."

This is a useful methodological lesson: a WL counterexample must control the number of actors and events, otherwise the signature is separated by size alone. The valid pair is S9, where \(n=m=6\) in the undirected reading and \(n=6,m=12\) in the directed reading, and the local structure is matched by construction.

### 4.5 Random search: where the collision lives

The script `scripts/11_wl_search.py` also performs a random search over small streams. The results are in `results/metrics/wl_search.json`:

| Regime | Graphs | Reachable | WL groups | Ambiguous groups | Labels (0/1) |
|---|---:|---:|---:|---:|---:|
| Ties allowed, \(\Delta\in\{\infty,0,1\}\) | 5,000 | 2,700 | 2,275 | **1** | 1,263 / 1,437 |
| Distinct times, \(\Delta\in\{\infty,1,2\}\) | 8,000 | 4,305 | 2,899 | **0** | 1,964 / 2,341 |
| Distinct times + `eid`, same \(\Delta\) | 8,000 | 4,305 | 3,796 | **0** | 1,964 / 2,341 |

The single ambiguous group in the tie regime is caused by the `eid` order of simultaneous events, which the default T-WL ignores. The JSON includes the two streams; the `true` label has an event cut and the `false` label does not, but the WL signatures coincide. Enabling `include_eid=True` splits the group (3,796 groups, zero ambiguous), confirming that the gap is the tie-break bookkeeping, not a structural failure of the pair-relative test. The plans call this "positivo por desempate"; the structural positive is the global S9 counterexample.

**Interpretation.** The pair-relative task P2 is often T-WL-separable on random small streams with distinct timestamps. The global task P1 is not: it requires distinguishing a connected temporal cycle from two disconnected temporal triangles, which is exactly the kind of global counting that 1-WL cannot do. This is consistent with the static biconnectivity literature: 1-WL can often separate a specific cut vertex from a specific non-cut vertex when the local neighbourhoods differ, but it cannot decide whether a graph is biconnected in general.

### 4.6 Why the failure is structural, not a training artefact

The S9 failure is not a matter of insufficient epochs or unlucky initialization. It is a collision of the invariant itself. The T-WL signature is equal, so any function of that signature is equal. The implemented `ActorEventMLP` is even more constrained: it has no aggregation, and its actor-feature array is *identical* under the S9 bijection (Proposition 5). Thus the 0% exact accuracy on E1-global S9 is forced by the representation, not by optimization. The E1-pair result (80%) is different because the source/target features break the symmetry: the pair task provides \((s,w)\) explicitly, and the features `is_source`, `is_target`, `arrival`, `forward_gap`, and `reaches_target` depend on the pair. The contrast between 80% (pair) and 0% (global) is the empirical signature of the expressivity gap.

---

## 5. Temporal Generalized Distance Weisfeiler–Lehman (T-GD-WL)

### 5.1 Motivation

The implemented T-WL sees a timestamped one-hop neighbourhood. Biconnectivity is a statement about the *set of all paths*: \(v\) is a cut for \((s,w)\) iff every path uses \(S_v\). A distance-augmented WL can see this because the pairwise profile \(D_T(u,v)\) can encode, for each pair, which events are unavoidable. The static analogue is Zhang et al.'s GD-WL: replace the local neighbourhood aggregation by an aggregation over all pairs weighted by a distance matrix. The temporal analogue replaces the static distance by a causal profile.

### 5.2 The causal profile

Let \(\mathcal{P}_W^{\Delta}(u,v)\) be the set of time-respecting paths from \(u\) to \(v\) in the window. For \(u\neq v\):

\[
\delta_W^{\Delta}(u,v)
=
\min\{\mathcal{T}(e_k):(e_1,\ldots,e_k)\in\mathcal{P}_W^{\Delta}(u,v)\},
\]

with \(\min\varnothing=+\infty\), and \(\delta(u,u)=-\infty\) by convention (the source is available before any event). This is the **earliest arrival time**. It is implemented per source by `tgbiconn.features.earliest_arrival`.

\[
\lambda_W^{\Delta}(u,v)
=
\max\{\mathcal{T}(e_1):(e_1,\ldots,e_k)\in\mathcal{P}_W^{\Delta}(u,v)\},
\]

with \(\max\varnothing=-\infty\); \(\lambda(v,v)\) is undefined because the empty path is excluded. This is the **latest departure time** that still reaches \(v\). It is implemented by `tgbiconn.features.latest_departure`.

\[
\eta_W^{\Delta}(u,v)
=
\min\{k:(e_1,\ldots,e_k)\in\mathcal{P}_W^{\Delta}(u,v)\},
\]

with \(\eta(u,u)=0\). This is the **minimum event count** (temporal hop distance).

\[
\mathsf{Dom}_W^{\Delta}(u,v)
=
\{e\in\mathcal{E}:\forall P\in\mathcal{P}_W^{\Delta}(u,v),\ e\in P\},
\]

the set of **event dominators** of the pair. The arc version is

\[
\mathsf{DomArc}_W^{\Delta}(u,v)
=
\{a\in A:\forall P\in\mathcal{P}_W^{\Delta}(u,v),\ a\in P\},
\]

the set of **transition dominators**. These are computed by `tgbiconn.dominators.source_cuts` and exposed as `tgbiconn.features.dominance_features`.

\[
\mathsf{GDom}_W^{\Delta}(u,v)
=
\{S\subseteq\mathcal{E}:\forall P\in\mathcal{P}_W^{\Delta}(u,v),\ P\cap S\neq\varnothing\},
\]

the family of **group dominators**. For an actor \(x\), let \(S_x\) be its incident events. The **group-cut multiplicity** is

\[
\kappa_x(u,v)
=
\min\{|A|:A\subseteq S_x,\ A\in\mathsf{GDom}_W^{\Delta}(u,v)\},
\]

with \(\kappa_x(u,v)=\infty\) if no subset of \(S_x\) separates the pair. This is Definition A4; it is computed by `oracle.kappa` (brute force) and `features.kappa_flow` (min-cut).

The **causal profile** is the tuple

\[
D_T(u,v)
=
\left(
\delta(u,v),\ \lambda(u,v),\ \eta(u,v),\
\mathsf{Dom}(u,v),\ \mathsf{DomArc}(u,v),\
(\kappa_x(u,v))_{x\in\mathcal{V}}
\right).
\]

It is a polynomial-size object per pair: \(O(N+\lvert\mathcal{V}\rvert)\) entries. The full tensor is \(O(\lvert\mathcal{V}\rvert^2(N+\lvert\mathcal{V}\rvert))\), which is the price of global biconnectivity information. The implementation computes the pieces on demand; it does not materialize the full tensor.

**Table 2. Profile components and their code counterparts.**

| Component | Meaning | Implemented by |
|---|---|---|
| \(\delta(u,v)\) | earliest arrival | `features.earliest_arrival` |
| \(\lambda(u,v)\) | latest departure | `features.latest_departure` |
| \(\eta(u,v)\) | minimum event count | shortest path on \(D_{ev}\) (not a named helper; derivable) |
| \(\mathsf{Dom}(u,v)\) | event dominators | `dominators.source_cuts` / `features.dominance_features` |
| \(\mathsf{DomArc}(u,v)\) | transition dominators | `dominators.source_cuts` (node-split arcs) |
| \(\kappa_x(u,v)\) | group-cut multiplicity | `oracle.kappa`, `features.kappa_flow`, `features.kappa_table` |

### 5.3 Algorithm 1: T-GD-WL\(^{\kappa}\)

The node-level form is the practical algorithm; the pairwise form is the one used in the expressivity theorem.

```
Algorithm 1: T-GD-WL^κ (node-level form)
Input: temporal graph G=(V,E,T), window W, wait Δ,
       profile oracle D_T, rounds L, injective hash
Output: stable colours χ^(L): V -> Color

1: for v in V:
2:     χ^(0)(v) <- hash("node", x_v, D_T(v,v))
3: for l = 1..L:
4:     for v in V:
5:         M(v) <- { { (D_T(v,u), χ^(l-1)(u)) : u in V } }
6:         χ^(l)(v) <- hash(χ^(l-1)(v), M(v))
7:     if partition(χ^(l)) == partition(χ^(l-1)):
8:         break
9: return χ^(L)
```

The pairwise form refines colours on ordered pairs:

\[
\chi^{(l)}(v,u)
=
\operatorname{hash}\!\left(
\chi^{(l-1)}(v,u),\
D_T(v,u),\
\left\{\!\!\left\{
\left(D_T(v,z),\ \chi^{(l-1)}(v,z),\ \chi^{(l-1)}(z,u)\right)
:z\in\mathcal{V}
\right\}\!\!\right\}
\right).
\]

This is the temporal analogue of 2-WL/GD-WL with a pair colour. The node-level form is a relaxation: it aggregates over \(u\) but does not keep the pair colour \(\chi(v,u)\). The theorem below is stated for the pairwise form, where equal pair colours imply equal profiles by injectivity of the hash.

**Remark 5.1 (what is implemented).** The profile primitives are implemented and tested; the refinement loop over \(D_T\) is **not** wired in the repository. The implemented WL is the 1-WL-style T-WL of §4.1. Algorithm 1 is a specification [D]; the theorems are about the specification, not a measurement of a trained T-GD-WL. This distinction is essential and is repeated in the abstract and the conclusion.

### 5.4 Properties of the causal profile

**Lemma 3 (asymmetry) [P/V].** \(\delta(u,v)\neq\delta(v,u)\) and \(\lambda(u,v)\neq\lambda(v,u)\) in general.

*Proof.* R7 is a directed temporal cycle \(s\to v\to w\to y\to s\) with increasing times. The reachability relation is asymmetric, so the earliest arrival and latest departure are asymmetric. The oracle and the features reproduce this in `results/metrics/features_checks.json` (R4, R5, R10). \(\square\)

**Lemma 4 (no triangle inequality) [P/V].** The earliest-arrival profile is not a metric: there are graphs with

\[
\delta(u,w) > \delta(u,v)+\delta(v,w).
\]

*Proof.* R10: \(u\to v@5\), \(v\to w@1\), \(W=[0,10]\), \(\Delta=\infty\). Then \(\delta(u,v)=5\), \(\delta(v,w)=1\), and \(\delta(u,w)=+\infty\), because the only \(v\to w\) event precedes \(u\)'s arrival at \(v\). Hence \(\infty>6\). The same failure holds for \(\eta\): \(\eta(u,v)=\eta(v,w)=1\) but \(\eta(u,w)=\infty\). \(\square\)

This is not a defect of the implementation; it is the temporal phenomenon. A temporal "distance" is causal and directed, and the classical metric axioms do not hold. Any GD-WL that treats \(\delta\) as a metric must be justified by the refinement, not by metric properties.

**Lemma 5 (causal composition) [P].** Let \(a=\delta(u,v)\) and \(b=\lambda(v,w)\). If \(a\le b\le a+\Delta\), then \(u\rightsquigarrow w\) and \(\delta(u,w)<\infty\).

*Proof.* Take a path \(P_1\in\mathcal{P}(u,v)\) arriving at \(a\) and a path \(P_2\in\mathcal{P}(v,w)\) departing at \(b\). The concatenation is time-respecting because \(a\le b\) and \(b-a\le\Delta\); hence it is a path from \(u\) to \(w\), and \(\delta(u,w)\) is finite. \(\square\)

This is the correct replacement for the triangle inequality: composition is conditional on the waiting constraint, not unconditional.

**Lemma 6 (latest departure and dominance) [P].** If every path from \(u\) to \(w\) passes through \(v\), then \(\lambda(u,w)\le\lambda(u,v)\).

*Proof.* Every path \(u\to w\) projects to a path \(u\to v\); its first event is a candidate for \(\lambda(u,v)\). Hence the maximum over paths \(u\to w\) is at most the maximum over paths \(u\to v\). \(\square\)

This links \(\lambda\) to dominance: a latest-departure drop along a pair is a necessary condition for a bottleneck, but not a sufficient one. The sufficient condition is \(\mathsf{GDom}\).

**Lemma 7 (\(\kappa\) is a cut criterion) [P/V].** For \(x\notin\{u,w\}\), \(x\) is an actor cut for \((u,w)\) iff \(\kappa_x(u,w)<\infty\). Moreover, \(\kappa_x(u,w)=1\) iff some event of \(S_x\) is an event cut for \((u,w)\), and \(\kappa_x(u,w)>1\) iff the cut is genuinely a group cut.

*Proof.* The first equivalence is Definition A4 and Proposition 1. The second is the definition of \(\kappa=1\): a singleton subset of \(S_x\) separates the pair, which is exactly an event cut. The third is the negation. \(\square\)

**Lemma 8 (monotonicity of \(\kappa\)) [P].** For a fixed pair \((u,w)\), \(\kappa_x(u,w)\) is monotone non-decreasing under window growth \(W_1\subseteq W_2\); the cut indicator \([\kappa_x<\infty]\) is monotone non-increasing.

*Proof.* \(\mathcal{P}_{W_1}(u,w)\subseteq\mathcal{P}_{W_2}(u,w)\). A hitting set for the larger path set is a hitting set for the smaller one, so the minimum for the larger is at least the minimum for the smaller. \(\square\)

The global cut set is not monotone (T5(b)); the per-pair quantity is. This is why persistence and appearance/disappearance rates are meaningful (`docs/definitions.md` §8): a fixed pair can only lose cuts as the window grows, but a sliding window can forget old events and oscillate.

### 5.5 Theorem 2: cut expressivity of T-GD-WL\(^{\kappa}\)

**Theorem 2 (cut expressivity) [P].** Let \(\mathcal{G}_1,\mathcal{G}_2\) be temporal graphs with the same number of actors. Suppose the pairwise T-GD-WL\(^{\kappa}\) colour multisets are equal and the stable colouring is discrete on ordered pairs. Then there is a bijection \(\varphi:\mathcal{V}_1\to\mathcal{V}_2\) such that, for all \(v,s,w\in\mathcal{V}_1\),

\[
\kappa^{(1)}_v(s,w)=\kappa^{(2)}_{\varphi(v)}(\varphi(s),\varphi(w)),
\]

\[
\mathsf{Dom}^{(1)}(s,w)=\varphi\!\left(\mathsf{Dom}^{(2)}(\varphi(s),\varphi(w))\right),
\qquad
\mathsf{DomArc}^{(1)}(s,w)=\varphi\!\left(\mathsf{DomArc}^{(2)}(\varphi(s),\varphi(w))\right).
\]

Consequently:

1. \(v\) is an actor cut for \((s,w)\) in \(\mathcal{G}_1\) iff \(\varphi(v)\) is an actor cut for \((\varphi(s),\varphi(w))\) in \(\mathcal{G}_2\);
2. \(e\) is an event cut for \((s,w)\) in \(\mathcal{G}_1\) iff \(\varphi(e)\) is an event cut for \((\varphi(s),\varphi(w))\) in \(\mathcal{G}_2\);
3. \(a\) is a transition cut for \((s,w)\) in \(\mathcal{G}_1\) iff \(\varphi(a)\) is a transition cut for \((\varphi(s),\varphi(w))\) in \(\mathcal{G}_2\).

*Proof.* Equal colour multisets plus discreteness give a bijection \(\varphi\) that preserves pair colours. In the pairwise refinement, the colour of \((v,u)\) includes \(D_T(v,u)\) as an explicit component; since the hash is injective, equal pair colours imply equal profiles. The profile contains the \(\kappa\) row and the dominance sets. By Lemma 7, \(\kappa_v(s,w)<\infty\) iff \(v\) is an actor cut; by the definition of \(\mathsf{Dom}\), \(e\in\mathsf{Dom}(s,w)\) iff every path uses \(e\), which is exactly B1; by the definition of \(\mathsf{DomArc}\), \(a\in\mathsf{DomArc}(s,w)\) iff every path uses \(a\), which is exactly B2. Therefore the three cut predicates are preserved. \(\square\)

**Remark 5.2 (the role of discreteness).** The discreteness assumption is the standard WL caveat: without it, equal colour multisets give a colour-preserving bijection only up to permutations within colour classes. The pairwise form mitigates this because the profile is attached to ordered pairs, but a fully general statement would use the colour class partition and compare the profile tensors class-wise. For the graph-level S9 corollary, discreteness is not needed: the \(\kappa\) profiles themselves differ between the two graphs.

**Corollary 2.1 (T-GD-WL\(^{\kappa}\) separates S9) [P/V].** On the S9 pair, the \(\kappa\)-augmented profile distinguishes the two graphs: in \(\mathcal{G}_{\triangle}\), \(\kappa_v(s,w)=\infty\) for every actor \(v\) and every pair \((s,w)\) with \(v\notin\{s,w\}\) (there is no actor cut); in \(\mathcal{G}_{\mathrm{cyc}}\), \(\kappa_v(s,w)<\infty\) for every actor \(v\) and some pair (all six are cuts). Hence the multiset of \(\kappa\) profiles differs, and by Theorem 2 the pairwise T-GD-WL\(^{\kappa}\) colour multisets cannot be equal. The algorithm decides P1 on the pair, unlike T-WL.

This corollary is almost immediate because \(\kappa\) is the cut oracle. The nontrivial question is whether a **distance-only** profile \((\delta,\lambda,\eta)\) suffices. The plans' C3 ("same earliest arrival, different dominance") is the candidate counterexample; it is **not verified** in the repository. The honest status is: \(\kappa\)-augmented T-GD-WL is sufficient by construction; distance-only T-GD-WL is open, and the static analogy (SPD-WL vs RD-WL) suggests that distance alone may fail. Zhang et al. use resistance distance precisely because shortest-path distance does not encode biconnectivity; the temporal analogue of resistance distance is not defined in this repository (N2/N14).

### 5.6 Theorem 3: conditional block-cut distinction

**Theorem 3 (conditional block-cut) [P/C].** Suppose a temporal block-cut structure \(\mathfrak{B}_T(\mathcal{G})\) is defined so that its vertex set, block set, and incidence relation are first-order definable from the profile tensor \(D_T\). If \(\mathcal{G}_1\equiv_\kappa\mathcal{G}_2\) via a profile-preserving bijection \(\varphi\), then

\[
\mathfrak{B}_T(\mathcal{G}_1)\cong\mathfrak{B}_T(\mathcal{G}_2)
\]

via \(\varphi\) extended to blocks. Consequently, pairwise T-GD-WL\(^{\kappa}\) with discrete colours distinguishes non-isomorphic \(\mathfrak{B}_T\) structures.

*Proof.* A first-order definable relation is preserved by any isomorphism of the underlying profile structure. The profile-preserving bijection \(\varphi\) is such an isomorphism; therefore it maps the definable vertex set, block set, and incidence relation of \(\mathcal{G}_1\) to those of \(\mathcal{G}_2\). The corollary follows from Theorem 2. \(\square\)

**Status.** The antecedent is exactly the open problem N1: the repository does not define \(\mathfrak{B}_T\), and Definitions 3.1–3.3 are candidates, not theorems. Theorem 3 is therefore a **conditional** result: it says that *if* the temporal block-cut structure is definable from the profile, then T-GD-WL\(^{\kappa}\) distinguishes it. It does not claim that such a structure exists, nor that the candidate definitions are trees. This is the honest form of the requested "Theorem 2" for block-cut structures.

**Why the conditional form is the right one.** A block-cut tree is a decomposition theorem, not a definition. In the static case, the tree follows from Menger's theorem and the fact that two maximal biconnected components share at most one vertex. In the temporal case, the analogous Menger statement is open (N2), the vertex-disjoint vs event-disjoint choice matters (N14), and the group-cut phenomenon means that "sharing an actor" is sharing a set of events, not a point. Defining the tree first and proving it later would be circular. The conditional theorem isolates the exact obligation: exhibit a profile-definable decomposition, then the expressivity follows.

### 5.7 Proposition 4: the temporal 2-FWL upper bound

**Proposition 4 (upper bound) [P/C].** Pairwise T-GD-WL\(^{\kappa}\) is simulated by temporal 2-FWL equipped with a transitive-closure oracle for reachability and a min-cut oracle for \(\kappa\). Hence

\[
\text{T-GD-WL}^{\kappa}
\;\preceq\;
\text{2-FWL}+\mathrm{TC}.
\]

The exact relationship with plain temporal 2-FWL (without the oracle) is open, because reachability and \(\kappa\) are not first-order definable in general.

*Proof sketch.* Temporal 2-FWL colours ordered pairs of elements of the temporal incidence structure (actors and events, with tail/head/time relations). The profile \(D_T(v,u)\) is computable from the oracle: \(\delta,\lambda,\eta\) by reachability, \(\mathsf{Dom}\) by dominator sets, \(\kappa\) by min-cut. Simulate each T-GD-WL round by aggregating over \(z\) the 2-FWL colours \((v,z)\), \((z,u)\) and the profile \(D_T(v,u)\); the induction on rounds is the standard 2-WL simulation of a pairwise refinement. The simulation uses the oracle only to compute the profile labels; the refinement itself is 2-FWL. \(\square\)

**Discussion.** In the static case, Zhang et al. show that GD-WL is bounded by 2-FWL and that Graphormer-GD matches GD-WL under sufficient width. The temporal case inherits the 2-FWL upper bound only with the reachability/min-cut oracle, because temporal reachability is a transitive-closure property and \(\kappa\) is a min-cut property, neither of which is first-order. This is a genuine difference from the static setting, not a technicality: it says that temporal biconnectivity is *harder* than static biconnectivity from a descriptive-complexity perspective. A plain 2-FWL temporal test may not see it; a 2-FWL+TC test does. The repository does not implement temporal 2-FWL, so the proposition is a proof sketch and a direction for future work.

---

## 6. Model Architecture and Implementation Details

### 6.1 What is actually implemented: `ActorEventMLP`

The training pipeline is `dl/train.py` with the model `dl/models.py::ActorEventMLP`. It is **not** a TGN. It is a pair of independent MLPs:

\[
\hat{y}^{\mathrm{actor}}_v = f_{\theta_A}\!\left(x^{\mathrm{actor}}_v\right),
\qquad
\hat{y}^{\mathrm{event}}_e = f_{\theta_E}\!\left(x^{\mathrm{event}}_e\right),
\]

where \(f_{\theta_A}\) and \(f_{\theta_E}\) are `_mlp` stacks: `Linear → ReLU` repeated `layers` times, then `Linear → 1`. The default in `train_overfit` is `hidden=96`, `layers=2`, `lr=1e-2`; the scripts override `hidden` to 64 (scripts 13–15) or 32 (script 17). The loss is a masked binary cross-entropy with a positive weight clipped to \([1,10]\) (`dl/metrics.py::masked_bce`, `_pos_weight`). The reported exact accuracy is graph-level: a graph counts as correct only if **all** actor bits and **all** event bits match (`exact_graph_correct`). The F1 is computed over the masked entries (`binary_f1`).

**Feature map.** The features are in `dl/features.py`. The actor matrix has 20 columns (`ACTOR_COLUMNS`), the event matrix has 19 (`EVENT_COLUMNS`). The transformations are `_squash(x)=x/(1+|x|)` for unbounded times and gaps, `_log1p(x)=log(1+x)` for degrees and counts, and `_delta_context(delta)` which returns `(1,0)` for \(\Delta=\infty\) and `(0, squash(delta))` otherwise.

| Group | Actor columns | Meaning |
|---|---|---|
| identity | `is_source`, `is_target` | pair flags |
| degree | `out_deg`, `in_deg`, `deg`, `out_nbrs`, `in_nbrs` | log1p degrees and distinct neighbours |
| time | `first_t`, `last_t`, `silence` | first/last event time, time since last event |
| reachability | `arrival`, `arrival_ok`, `reaches_target`, `forward_gap`, `forward_ok` | earliest arrival, reachability to target, best forward gap |
| context | `n_actors`, `src_out`, `tgt_in`, `delta_inf`, `delta_norm` | graph size, source out-degree, target in-degree, \(\Delta\) encoding |

| Group | Event columns | Meaning |
|---|---|---|
| time | `t`, `gap`, `gap_u`, `gap_v` | absolute time, global gap, gap at tail, gap at head |
| degree | `out_deg_u`, `in_deg_v`, `deg_u`, `deg_v` | degrees at the endpoints before the event |
| context | `src_out`, `tgt_in`, `n_actors` | source/target degrees, graph size |
| role | `u_source`, `v_target`, `u_target`, `v_source` | endpoint-pair flags |
| reachability | `from_source`, `to_target` | event is reachable from source / reaches target |
| context | `delta_inf`, `delta_norm` | \(\Delta\) encoding |

The **causal cutoff** is `snapshot(stream, delta, source, target, t_max)`: it filters the stream to \(t\le t_{\max}\) before computing any feature. This is the no-leakage unit. The tests `test_snapshot_filters_events_after_cutoff` and `test_snapshot_ignores_future_suffix` check that two streams with the same prefix and different suffixes produce identical snapshots. The split is graph-level and stratified by family (`dl/data.py::split_graphs`), with no overlap (`check_no_overlap`).

**What is missing.** There is no memory, no message passing, no attention, no multi-head aggregation, and no temporal neighbourhood sampler. The class `dl/tgn.py::TemporalMessagePassing` has a `message_encoder`, a `GRUCell`, and a `projection`, but its `forward` returns `torch.zeros(...)` and the class is not used by `train_overfit`. The comment in the file says "Iteracao causal simplificada por eventos no batch" but the body is a stub. The article therefore describes the implemented model as a **causal-feature MLP baseline**, not a TGN.

### 6.2 Proposition 5: the feature map collides on S9

The E1-global result on S9 is 0% exact accuracy. This is not an optimization failure. The feature map itself is not injective on the cut-relevant structure.

**Proposition 5 (feature-map collision) [P/V].** Let \(\mathcal{G}_{\triangle}\) and \(\mathcal{G}_{\mathrm{cyc}}\) be the S9 pair, and let \(F_A\) be the actor feature map of `dl.features.actor_features` with `source=None, target=None` (the global task), and \(F_E\) the event feature map of `event_features` with the same arguments. Then:

1. there is a bijection \(\varphi\) (the `BIJECTION` of `dl/counterexample.py`) such that
   \[
   F_A^{\triangle}(v)=F_A^{\mathrm{cyc}}(\varphi(v))
   \qquad\text{for all }v\in\mathcal{V};
   \]
2. the event-feature multisets are equal:
   \[
   \{\!\!\{F_E^{\triangle}(e):e\in\mathcal{E}_{\triangle}\}\!\!\}
   =
   \{\!\!\{F_E^{\mathrm{cyc}}(e):e\in\mathcal{E}_{\mathrm{cyc}}\}\!\!\}.
   \]

Consequently, for **any** weights \(\theta\) of `ActorEventMLP`, the actor logits on the two graphs are equal under \(\varphi\), and the event logits are equal as multisets. Since the global actor labels are \(0\) on \(\mathcal{G}_{\triangle}\) and \(1\) on \(\mathcal{G}_{\mathrm{cyc}}\), no \(\theta\) can make all actor bits correct on both graphs. Hence exact graph-level accuracy on the S9 pair is \(0\) for every parameter setting, independent of training.

*Proof.* The equalities are a finite computation. We verified them directly:

```
actor_x(triangles) == actor_x(cycle)[BIJECTION]   -> True
sorted(event_x(triangles)) == sorted(event_x(cycle)) -> True
```

The model applies the same MLP to each feature vector and has no positional or graph-level readout, so it is permutation-equivariant: equal feature vectors give equal logits. The labels differ (all zeros vs all ones for actors; 6 vs 12 positives for the directed events), so at least one graph is wrong for every \(\theta\). \(\square\)

**Why the pair task is different.** `build_sample(task="pair")` sets `source` and `target`, and the actor/event features include `is_source`, `is_target`, `arrival`, `reaches_target`, `forward_gap`, `from_source`, `to_target`. These break the S9 symmetry; the pair task is a different function, and E1-pair reaches 80% exact accuracy. The contrast is the cleanest empirical demonstration of the difference between P2 (pair-relative) and P1 (global) in this repository.

**Caveat.** Proposition 5 is about the specific feature map and the global task. It does not say that *any* per-node model fails; a model with access to the edge list, the graph-level label, or a cut oracle could succeed. It says that the implemented representation cannot, which is exactly the claim needed to explain the 0% result without invoking training noise.

### 6.3 A TGN instantiation with profile injection [D]

The following is the architecture specified by the project plans (`plans/01_fundamentacao_teorica.md` §7.3) and consistent with the implemented feature primitives. It is **not** implemented; `dl/tgn.py` is a stub. We state it because the expressivity theorem in §6.4 is about this specification.

**Memory.** Each actor \(v\) has a memory \(h_v(t)\in\mathbb{R}^d\), initialized to zero. For an event \(e=(u,v,t)\), let \(\Delta t_u=t-t_u^{\mathrm{last}}\) and \(\Delta t_v=t-t_v^{\mathrm{last}}\), where \(t_v^{\mathrm{last}}\) is the last event time of \(v\) before \(t\).

**Functional time encoding.** Following TGAT (Xu et al., 2020), use

\[
\Phi(\Delta t)
=
\left[
\cos(\omega_1\Delta t),\sin(\omega_1\Delta t),\ldots,
\cos(\omega_{d/2}\Delta t),\sin(\omega_{d/2}\Delta t)
\right],
\qquad
\omega_i=\frac{1}{10000^{(i-1)/(d/2)}}.
\]

\(\Phi\) is a functional, injective (for distinct \(\Delta t\) in a bounded range) encoding of the time gap; it is not a learned embedding table, so it generalizes to unseen gaps.

**Message.** For event \(e=(u,v,t)\),

\[
m_e
=
\mathrm{MLP}_m\!\left(
h_u(t^-),\ h_v(t^-),\ x_e,\
\Phi(\Delta t_u),\ \Phi(\Delta t_v)
\right).
\]

**Temporal attention with profile injection.** For actor \(v\) at time \(t\), over its temporal neighbours \(u\) with last event time \(t_u\),

\[
\alpha_{vu}
=
\mathrm{softmax}_u\!\left(
\frac{(W_Q h_v)^\top (W_K h_u)}{\sqrt{d}}
+
\psi_1\!\left(D_T(v,u)\right)
\right),
\]

\[
a_v
=
\sum_{u}\alpha_{vu}\,W_V h_u,
\qquad
h_v(t)
=
\mathrm{GRU}\!\left(
h_v(t^-),\
\mathrm{MLP}_o\!\left(
\left[a_v,\ \psi_2(D_T(v,v)),\ \Phi(\Delta t_v)\right]
\right)
\right).
\]

**Readout.**

\[
\hat{y}_v
=
\mathrm{MLP}_{\mathrm{out}}\!\left(h_v(t),\ \psi_2(D_T(v,v))\right),
\qquad
\hat{y}_e
=
\mathrm{MLP}_{\mathrm{edge}}\!\left(m_e,\ \psi_1(D_T(u,v))\right).
\]

The functions \(\psi_1,\psi_2\) are MLPs on the profile features: \(\delta,\lambda,\eta\), the dominance indicators, and the \(\kappa\) row. The profile is computed **causally**, using only events up to \(t\); this is the same cutoff as `snapshot`. The attention is over the active temporal neighbours, not all historical events, which keeps the cost comparable to PINT.

```
                         ┌──────────────────────────────┐
   events e=(u,v,t) ────►│  message MLP  m_e            │
                         │  h_u(t⁻), h_v(t⁻), x_e, Φ(Δt)│
                         └──────────────┬───────────────┘
                                        │
                         ┌──────────────▼───────────────┐
                         │  temporal attention α_vu     │
                         │  + ψ₁(D_T(v,u))              │
                         └──────────────┬───────────────┘
                                        │
                         ┌──────────────▼───────────────┐
                         │  GRU memory update h_v(t)    │
                         │  + ψ₂(D_T(v,v)), Φ(Δt_v)     │
                         └──────────────┬───────────────┘
                                        │
                         ┌──────────────▼───────────────┐
                         │  readout  ŷ_v, ŷ_e           │
                         └──────────────────────────────┘
```

**Design constraints.** The profile injection must not include the supervised label "is cut"; it contains only structural quantities (distance, dominance, \(\kappa\)). This is the same anti-circularity rule as in Zhang et al. and in `plans/01` §7.4: including the label would make the expressivity theorem trivial and useless. The \(\kappa\) row is a structural quantity computed by min-cut, not the label; it is allowed, but it must be computed causally.

### 6.4 Theorem 6: neural equivalence

**Theorem 6 (neural equivalence) [P/C].** Consider the TGN specification of §6.3.

(a) **Upper bound.** Any TGN whose layer computes a function of the multiset of neighbour states and edge labels is at most as expressive as T-WL; adding the profile \(D_T\) gives at most T-GD-WL\(^{\kappa}\). Formally, if two nodes have the same T-GD-WL\(^{\kappa}\) colour, their representations are equal for every parameter setting.

(b) **Exactness.** Conversely, for any finite temporal graph and any T-GD-WL\(^{\kappa}\) colouring, there exists a TGN of the specified form with sufficiently many heads/layers and injective MLPs (Xu et al., 2019) that realizes the colouring. Hence, under those conditions, the architecture has exactly the same expressive power as T-GD-WL\(^{\kappa}\).

(c) **Implemented baseline.** The `ActorEventMLP` is the no-aggregation special case. It is at most as expressive as the feature partition, which Proposition 5 shows is strictly coarser than the \(\kappa\)-profile on S9. Hence the implemented model is strictly weaker than T-GD-WL\(^{\kappa}\), and the E1-global failure is consistent with the theory.

*Proof.* (a) Induction on layers. A local message-passing layer computes a function of the multiset of neighbour states and edge labels; the T-WL colour is the universal invariant of that computation (Xu et al., 2019). Adding the profile labels refines the colour to T-GD-WL\(^{\kappa}\); if two nodes have the same refined colour, the induction hypothesis gives equal states, and the injective hash ensures that the colour determines the multiset. (b) The colour refinement is a fixed-point computation on a finite domain. Choose the aggregation to be injective (sum over a sufficiently large feature space, or attention with enough heads), and choose the MLPs to be injective on the finite set of colour tuples; universal approximation gives the required functions. The readout decodes the cut label from the colour. This is the standard "GNN as WL" argument (Xu et al., 2019; Morris et al., 2019), with the profile as an additional input feature. (c) The `ActorEventMLP` has no aggregation: its representation is \(f_\theta(F(v))\), a per-node function of the feature vector. Proposition 5 exhibits two graphs with the same feature multiset and different labels, so no per-node function can be exact on both. \(\square\)

**Caveats.** (b) is conditional on the architecture being implemented and on the finite-domain/injectivity assumptions. The current code does not implement the architecture; `TemporalMessagePassing.forward` returns zeros. The theorem is a statement about the specification, not a measurement. The upper bound (a) is the meaningful direction for the negative result: it says that the proposed architecture cannot exceed T-GD-WL\(^{\kappa}\), so the profile is the ceiling. The lower bound (b) says the ceiling is attainable in principle; it is the target for future work.

**Relation to Zhang et al.** In the static case, Zhang et al. prove that Graphormer-GD matches GD-WL under sufficient width and heads. Theorem 6 is the temporal analogue, with two differences: (i) the profile is causal and asymmetric; (ii) the upper bound is 2-FWL+TC (Proposition 4), not plain 2-FWL. The temporal theorem is therefore weaker in its upper bound and stronger in its data requirements (the profile is more expensive).

### 6.5 Complexity analysis

**Table 3. Time and space complexity.** \(N=|\mathcal{E}|\), \(M\) is the number of continuation arcs, \(\lvert\mathcal{V}\rvert\) the number of actors, \(d\) the hidden width, \(L\) the number of WL rounds, and \(\mathrm{MF}\) the cost of a max-flow on the event DAG.

| Operation | Time | Space | Note |
|---|---|---|---|
| Build \(D_{ev}^{s}\) | \(O(N\log N+M)\) | \(O(N+M)\) | sorting + arcs; \(M=O(N^2)\) worst case when an actor has many events and \(\Delta=\infty\) |
| Reachability, one source | \(O(N+M)\) | \(O(N+M)\) | BFS on \(D_{ev}^{s}\); the scan version is \(O(N)\) after sorting |
| Reachability, all sources | \(O(\lvert\mathcal{V}\rvert(N+M))\) | \(O(\lvert\mathcal{V}\rvert(N+M))\) | bitsets reduce the constant |
| Immediate dominators, one source (DAG) | \(O(N+M)\) target; \(O(N\cdot h)\) implementation | \(O(N+M)\) | \(h\) is the dominator-tree height; the code uses `_intersect` without binary lifting |
| Event cuts, all sources | \(O(\lvert\mathcal{V}\rvert(N+M))\) | \(O(\lvert\mathcal{V}\rvert(N+M))\) | union of proper ancestors of \(\omega_w\) |
| Transition cuts, all sources | \(O(\lvert\mathcal{V}\rvert(N+M))\) | \(O(\lvert\mathcal{V}\rvert(N+M))\) | node splitting |
| Exact actor cuts | \(O(\lvert\mathcal{V}\rvert^2(N+M))\) | \(O(N+M)\) | one DAG per source, one removal per actor; `exact_actor_cuts` |
| Conservative actor cuts | \(O(\lvert\mathcal{V}\rvert(N+M))\) | \(O(N+M)\) | event cuts mapped to endpoints; strict subset |
| \(\kappa\) by flow, one pair | \(O(\mathrm{MF}(N,M))\) | \(O(N+M)\) | `kappa_flow` |
| \(\kappa\) table, one source-target | \(O(\lvert\mathcal{V}\rvert\cdot\mathrm{MF}(N,M))\) | \(O(N+M)\) | `kappa_table` |
| T-WL, one round | \(O(N+\lvert\mathcal{V}\rvert\log\deg)\) | \(O(N+\lvert\mathcal{V}\rvert)\) | sorting the incident messages |
| T-WL, \(L\) rounds | \(O(L(N+\lvert\mathcal{V}\rvert\log\deg))\) | \(O(N+\lvert\mathcal{V}\rvert)\) | stops at the fixed point |
| T-GD-WL profile | \(O(\lvert\mathcal{V}\rvert^2(N+\lvert\mathcal{V}\rvert))\) | \(O(\lvert\mathcal{V}\rvert^2(N+\lvert\mathcal{V}\rvert))\) | full tensor; computed on demand |
| T-GD-WL, one round | \(O(\lvert\mathcal{V}\rvert^2)\) hashing | \(O(\lvert\mathcal{V}\rvert^2)\) | pairwise form |
| Temporal 2-FWL, one round | \(O(\lvert\mathcal{V}\rvert^3)\) | \(O(\lvert\mathcal{V}\rvert^2)\) | ordered pairs; +TC oracle for the profile |
| TGN, one event | \(O(d^2+d\cdot k)\) | \(O(\lvert\mathcal{V}\rvertd+N d)\) | \(k\) temporal neighbours; memory is \(\lvert\mathcal{V}\rvertd\) |
| Incremental dominator insertion | \(O(\mathrm{indeg}(e)\cdot h)\) | \(O(N+M)\) | `IncrementalDominators.append`; \(h\) tree height |

The table separates the **documented target** from the **implementation**. The `dominators.immediate_dominators` docstring claims \(O(N+M)\) with LCA, but the code's `_intersect` walks the idom chain, so the worst case is \(O(N\cdot h)\) per source. The scale benchmark (§7.8) reflects this: at \(N=1000\), \(\lvert\mathcal{V}\rvert=50\), \(\Delta=\infty\), event cuts take 1.107 s and exact actor cuts 10.584 s; the smaller instance \(N=1000\), \(\lvert\mathcal{V}\rvert=20\), \(\Delta=2\) takes 0.185 s and 0.378 s. The bottleneck is the \(\lvert\mathcal{V}\rvert^2\) removals for exact actor cuts, not the DAG construction.

**Comparison with standard temporal MPNNs.** A standard TGN updates memory in \(O(d^2+d\cdot k)\) per event and stores \(O(\lvert\mathcal{V}\rvertd+N d)\); it is linear in the stream. The T-GD-WL profile is quadratic in actors and linear in events, plus the min-cut cost for \(\kappa\). The exact actor-cut algorithm is quadratic in actors and linear in the DAG; the conservative approximation is linear. This is the expected trade-off: biconnectivity is a global property, and the exact version pays a global price. The incremental dominators reduce the per-insertion cost to the in-degree times the tree height, with measured speedups of 161×–5,386× over recomputation (§7.8).

---

## 7. Experiments

### 7.1 Protocol, environment, and artifacts

All experiments are **synthetic**. The environment is Windows with Python 3.12 (`venv312`), NumPy, and PyTorch; the full suite is

```
.\venv312\Scripts\python.exe -m pytest -q     ->  360 passed in 3.42s
```

The metrics files in `results/metrics/` are deterministic and contain no wall-clock values; timings live only in `results/raw/`, as stated in `results/README.md`. Every number quoted below is either read from those files or reproduced by the command in Appendix B.

**The protocol is a screening test, not a benchmark.** `scripts/15_e1_evaluation.py` builds 25 graphs (5 seeds \(\times\) 5 families), splits them **by graph**, stratified by family, with fractions \((0.70,0.15,0.15)\) (`dl/data.py::split_graphs`), giving 15 train, 5 validation, and 5 test graphs. The validation list is computed but **never used**: `train_overfit` is called on the 15 training graphs and the model is evaluated once on the 5 test graphs. `train_overfit` stops when the *training* exact accuracy reaches 1.0, or after `patience=800` epochs without improvement, or at the epoch cap. Consequently, each test graph is worth 20 percentage points, and the experiment measures whether a model that has memorized 15 graphs transfers to 5 unseen ones. It is a sanity screen for the representation, not an estimate of generalization error.

**Table 4. Artifacts and their commands.**

| Artifact | Content | Command |
|---|---|---|
| `metrics/examples_R1_R10.json` | 13 memo cases R1–R10, witnesses, hashes | `scripts/01_verify_examples.py` |
| `metrics/random_checks.json` | 3,084 differential checks vs oracle and `networkx` | `scripts/02_random_checks.py` |
| `raw/scale_benchmark.json` | runtime of the four label algorithms | `scripts/03_scale_benchmark.py` |
| `metrics/actor_approximation.json` | conservative-approximation recall by \(\Delta\) | `scripts/04_approximation_error.py` |
| `metrics/incremental_checks.json` | 4,851 idom + 4,851 cut checks after each insertion | `scripts/05_incremental_check.py` |
| `raw/incremental_benchmark.json` | incremental vs recompute wall-clock | `scripts/06_incremental_benchmark.py` |
| `metrics/features_checks.json` | 6,012 \(\kappa\)/dominance/criticality checks | `scripts/08_features_check.py` |
| `metrics/dl_overfit.json` | 10-graph overfit sanity | `scripts/10_overfit_baseline.py` |
| `metrics/wl_search.json` | WL search: S1 vs S2, 21,000 random streams | `scripts/11_wl_search.py` |
| `metrics/wl_counterexample.json` | S9 WL collision and cut labels | `scripts/12_wl_counterexample.py` |
| `metrics/dl_overfit_s9_global.json` | S9 overfit (10 graphs) | `scripts/13_overfit_s9_global.py` |
| `metrics/e1_global_s9.json` | S9 global (20 graphs) | `scripts/14_e1_global_s9.py` |
| `metrics/e1_pair_evaluation.json`, `e1_global_evaluation.json`, `e1_consolidated_report.json` | E1 split results | `scripts/15_e1_evaluation.py`, `scripts/16_consolidate_e1.py` |
| `metrics/e2_delta_robustness.json` | "E2" \(\Delta\) loop (see §7.9: not a valid ablation) | `scripts/17_e2_robustness.py` |

The single runner `scripts/00_check_all.py` executes the deterministic checks in order.

### 7.2 Synthetic families

The generators are in `tgbiconn/synthetic.py`; each instance carries a `planted` dictionary (what the construction should produce) and a `labels` dictionary (what the removal oracle actually produces), so a generator bug surfaces as a divergence rather than as new data.

**Table 5. Synthetic families.** Sizes are for seed 0; `generate` draws `left,right ∈ [1,3]` (S1, S2), `length ∈ [2,5]` (S4), and `block ∈ {order, delta}` (S5) from the seed.

| ID | Family | Construction (seed 0) | \(n\) | \(m\) | Pair labels \((s,w)\) | Global actor cuts |
|---|---|---|---:|---:|---|---|
| S1 | T-Hourglass | \(s\to l_i\) at \(t=1\), \(s\to b\) at 3, \(b\to w\) at 4, \(r_i\to w\) at 5; every edge duplicated (`multiplicity=2`) | 7 | 12 | \(\{b\}\), \(\kappa_b=2\); **no** event or transition cut | \(\{b\}\) |
| S2 | T-Cycle | two independent temporal routes \(s\to a_\bullet\to w\) and \(s\to b_\bullet\to w\) | 6 | 6 | \(\varnothing\) | \(\{1,2,3,4\}\) |
| S4 | T-Chain | \(s\to a_1\to\cdots\to a_k\to w\) with increasing times | 7 | 6 | all internal actors, **all** events, **all** transitions | \(\{1,\dots,5\}\) |
| S5 | T-Diamond | valid route \(s\to a\to w\); blocked route \(s\to b\to w\), blocked either by order (\(b\to w\) at 1 before \(s\to b\) at 3) or by \(\Delta\) (\(s\to b\) at 1, \(b\to w\) at 5, \(\Delta=2\)) | 4 | 6 | \(\{a\}\), events \(\{1,2\}\), transition \(\{(1,2)\}\) | \(\{a\}\) |
| S9 | T-Counterexample | two directed temporal triangles vs a directed temporal 6-cycle | 6 | 12 | \(\varnothing\) | \(\varnothing\) (triangles) vs \(\mathcal{V}\) (cycle) |

Two lessons are already visible in the table.

1. **S1 is a genuine group cut.** With `multiplicity=2` every incident event of \(b\) has a twin at \(t+0.1\), so no single event is necessary, yet the actor is: \(\kappa_b=2\). This is the temporal analogue of R1, and it is exactly the case the conservative approximation cannot see (§7.7).
2. **The quantifier matters (S2).** For the pair \((s,w)\) the cycle has no cut, but globally actors \(1,\dots,4\) are cuts: \(a_1\) is the unique route to \(a_2\), so it separates \((s,a_2)\). A model evaluated on P1 must therefore learn a property of *all pairs*, not of the queried pair. This is the structural reason why the global task is harder than the pair task, independently of any WL argument.

### 7.3 Baselines: what exists

There is **no neural baseline comparison** in this repository. The only trained model is `ActorEventMLP`; `dl/tgn.py::TemporalMessagePassing` is a stub whose `forward` returns zeros, and TGN, TGAT, JODIE, DyRep, PINT, and CAW-N are not implemented. The comparisons that do exist are:

* **exact oracle vs conservative approximation** (algorithmic, §7.7);
* **pair-relative vs global task** (same model, same features, §7.4);
* **directed vs undirected T-WL**, and `eid` on/off (§7.6);
* **T-WL vs the \(\kappa\)-profile** (the separation of Corollary 2.1, verified by the oracle labels).

Any claim of the form "our method beats TGN" would be unsupported by this code base, and we make none.

### 7.4 E1: pair-relative and global tasks

`scripts/15_e1_evaluation.py` trains one `ActorEventMLP` per task (`hidden=64`, `layers=2`, `lr=1e-2`, Adam, masked BCE with positive weight clipped to \([1,10]\)). The pair task provides \((s,w)\) to the featurizer; the global task passes `source=None, target=None` and labels every actor and event.

**Table 6. E1 results (5 held-out graphs each).**

| Task | Train / val / test | Epochs run | Exact accuracy | F1 actor | F1 event |
|---|---|---|---:|---:|---:|
| E1-pair | 15 / 5 / 5 | 701 | **0.800** (4/5) | 0.8889 | 0.9231 |
| E1-global | 15 / 5 / 5 | 1,401 | **0.200** (1/5) | 0.6667 | 0.8182 |

**Sanity check that the pipeline can fit.** `scripts/10_overfit_baseline.py` trains on 10 graphs (S1\(\times\)2, S2\(\times\)2, S4\(\times\)2, S5\(\times\)4) and evaluates on the same 10. Training reaches exact accuracy 1.0 at epoch 100 (loss \(1.8664\to0.0068\)), with F1 actor = F1 event = 1.0. The pipeline is therefore capable of representing these labels; the E1-global failure is not a broken trainer.

**Reading the numbers.** The drop from 0.800 to 0.200 is consistent with the theory but is *not* a proof of it, because the test sets are tiny and the JSONs do not record which graph failed. The dedicated S9 runs (§7.5) are the controlled version of the same phenomenon: on S9 alone, with training and evaluation on the same graphs, exact accuracy is 0.0 in both runs. The E1-global test set contains exactly one S9 graph, but we do **not** infer that this graph is the failure: a single S9 instance can be labelled correctly by luck (e.g. a triangles instance whose six positive events happen to be separated by the event features). What the dedicated runs establish is the impossibility for the *pair*, which is a statement about the two graphs together, not about either one alone.

The pair task succeeds because the features are pair-aware: `is_source`, `is_target`, `arrival`, `arrival_ok`, `reaches_target`, `forward_gap`, `forward_ok`, `from_source`, `to_target` all depend on \((s,w)\). The global task removes exactly this information. The contrast is the empirical signature of the difference between P2 and P1, and it matches Proposition 5: the global feature map is invariant under the S9 symmetry, while the pair feature map is not.

### 7.5 S9: the controlled failure

**Table 7. S9 global task, training and evaluation on the same graphs (pure overfit).**

| Run | Graphs (triangles / cycle) | Epochs (cap) | Final loss | Exact | F1 actor | F1 event |
|---|---|---|---:|---:|---:|---:|
| `13_overfit_s9_global` | 10 (5 / 5) | \(\le 3000\), `hidden=64` | 0.9242 | **0.000** | 0.400 | 0.900 |
| `14_e1_global_s9` | 20 (10 / 10) | \(\le 3000\), `hidden=64` | 0.9244 | **0.000** | 0.400 | 0.900 |

The important detail is that these are **training-set** accuracies: the model is asked to memorize the very graphs it is fitted on, and it cannot. This is the empirical form of Proposition 5. The F1 numbers are also diagnostic. The actor F1 of 0.4 is exactly what the collision forces. The six actors of each graph fall into three feature orbits of two actors each (the classes \(X,Y,Z\) of Appendix A.1), and \(\varphi\) maps each orbit of the triangles to the same orbit of the cycle. Each orbit therefore has one logit value that must be simultaneously negative (triangles label 0) and positive (cycle label 1). If \(k\in\{0,1,2,3\}\) orbits are above threshold, then true positives are \(2k\) of the 6 positive cycle actors and false positives are \(2k\) (the matching triangle actors), so precision \(=1/2\), recall \(=k/3\), and F1 \(=2k/(3+2k)\). The reported 0.4 corresponds to \(k=1\): precision \(0.5\), recall \(1/3\). Exact graph accuracy is 0 for every \(k\), because each orbit is wrong on exactly one of the two graphs; the F1 can be traded between 0 and \(2/3\) but never reaches 1.

**Why the loss cannot go to zero.** The model computes \(f_\theta(F_A(v))\) with a single \(f_\theta\) for all actors. Proposition 5 gives \(F_A^{\triangle}(v)=F_A^{\mathrm{cyc}}(\varphi(v))\) for all \(v\). Hence \(\hat y^{\triangle}_v=\hat y^{\mathrm{cyc}}_{\varphi(v)}\). Correctness on both graphs would require all six logits of the triangles to be negative *and* all six logits of the cycle to be positive, i.e. the same six numbers to be simultaneously \(<0\) and \(>0\). No \(\theta\) satisfies this. The 0.0 is therefore a theorem about the code, not a training artefact; the residual loss of \(\approx 0.92\) is the floor imposed by the conflicting labels on identical features (its exact value depends on the positive weights).

### 7.6 WL audit

**Table 8. S9 collision, round by round.**

| Variant | Source | \(n\) | \(m\) | Rounds checked | Signature equal | Corresponding colours | Actor cuts | Event cuts |
|---|---|---:|---:|---|---|---|---|---|
| Undirected, strict time | `dl/counterexample.py` | 6 | 6 | 0–6 | yes | 6/6 | \(\varnothing\) vs 6 | 6 vs 6 |
| Directed, `eid` tie-break | `tgbiconn/synthetic.py` | 6 | 12 | 0–6 | yes | 6/6 | \(\varnothing\) vs 6 | 6 vs 12 |

The undirected run is the one in `results/metrics/wl_counterexample.json` (`wl_same: true`, `node_colors_match` all true, `two_triangles.reachable_pairs: 12`, `six_cycle.reachable_pairs: 20`). The directed run was checked with `wl_signature(..., directed=True)` for rounds 0–6 and with `wl_colors` compared under `BIJECTION`; both agree. Note that the two readings disagree on the *event* labels (6 vs 6 undirected, 6 vs 12 directed) while agreeing that the *actor* labels separate the pair. The directed event difference is not a degree artefact: the oracle labels the three forward edges of each triangle and none of the reverse edges, because a reverse edge is redundant with a two-step forward route (for example \(w_1\to v_1\) at 1 followed by \(v_1\to u_1\) at 3 makes the reverse of \(u_1\to v_1\) unnecessary). In the directed 6-cycle the oracle reports all twelve events as cuts, because each pair has a unique temporal route and every event lies on the route of some pair.

**Random search.** `scripts/11_wl_search.py` generates 5,000 streams with ties and 8,000 with distinct timestamps, keeps the reachable ones (2,700 and 4,305), groups them by WL signature, and checks whether any group mixes labels. The result (§4.5, Table in §4.5) is **1 ambiguous group** in the tie regime and **0** in both distinct-time regimes (with and without `eid`). The single ambiguous group is reproduced in the JSON: two 3-actor, 5-event streams at \(\Delta=0\), one with an event cut and one without, separated only by the `eid` order of simultaneous events, which the default T-WL ignores. Enabling `include_eid=True` splits the group (3,796 groups, 0 ambiguous).

This is a two-sided result and should be reported as such: on random *pair-relative* instances with distinct timestamps, T-WL is a strong separator; the structural failure appears on the *global* task (S9) and on tie-heavy instances where the tie-break is semantically relevant.

**S1 vs S2 is not a counterexample.** Part A of the search compares T-Hourglass with T-Cycle over \(\{1,2,3\}^2\times\{0,\dots,4\}\) rounds: 45 comparisons, 0 with equal \((n,m)\), 0 hits. The families differ in size for every parameter pair, so the comparison tests size, not biconnectivity. The JSON records this explicitly in `s1_vs_s2.note`.

### 7.7 Core correctness

**Table 9. Deterministic checks.** All rows have `failed: 0`.

| Artifact | Check | Count | Seed |
|---|---|---:|---|
| `examples_R1_R10.json` | memo cases R1–R10 (13 cases incl. R8a/R8b windows) | 13/13 passed | — |
| `random_checks.json` | actor cuts vs removal oracle | 400 | 20261120 |
| | event cuts vs oracle | 400 | |
| | transition cuts vs oracle | 400 | |
| | conservative \(\subseteq\) exact | 400 | |
| | immediate dominators vs `networkx` | 1,384 | |
| | T1 vs `networkx.articulation_points` | 100 | |
| `features_checks.json` | \(\kappa\) by flow vs brute force | 5,460 | 20261125 |
| | dominance features vs `source_cuts` | 432 | |
| | criticality vs brute force | 120 | |
| `incremental_checks.json` | incremental idom after each insertion | 4,851 | 20261123 |
| | incremental cuts after each insertion | 4,851 | |

The random checks use 100 random streams over \(\Delta\in\{0,1,2,\infty\}\) and 100 random static graphs; the feature checks use 40 streams over \(\Delta\in\{0,1,\infty\}\); the incremental checks use 100 insertion sequences over \(\Delta\in\{0,1,\infty\}\). Together they are the empirical basis for marking A1–A4, B1–B2, T1, T3–T6, and Lemmas 3–8 as **[V]**.

**Table 10. Conservative approximation of actor cuts (200 streams per \(\Delta\), `scripts/04_approximation_error.py`).**

| \(\Delta\) | Cases with exact cuts | Conservative found | Missed | Recall |
|---|---:|---:|---:|---:|
| 0 | 21 | 16 | 5 | 0.7619 |
| 1 | 69 | 54 | 15 | 0.7826 |
| 2 | 90 | 71 | 19 | 0.7889 |
| \(\infty\) | 102 | 78 | 24 | 0.7647 |

The conservative approximation is the set of actors incident to an event cut for some pair. It is always a subset of the exact set (checked 400/400) and misses precisely the group cuts with \(\kappa>1\). Its recall is flat in \(\Delta\) (0.76–0.79), which is expected: \(\Delta\) changes which pairs are reachable and which events are cuts, but not the fraction of cuts that are genuinely group cuts in this generator.

### 7.8 Scale and incremental maintenance

**Table 11. Scale benchmark, `scripts/03_scale_benchmark.py` (single run, wall-clock, `results/raw/scale_benchmark.json`).** Times in seconds.

| \(N\) | \(\lvert\mathcal{V}\rvert\) | \(\Delta\) | Arcs | Event cuts | Transition cuts | Exact actor | Conservative | \(t_{\text{event}}\) | \(t_{\text{trans}}\) | \(t_{\text{exact}}\) | \(t_{\text{cons}}\) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | 20 | \(\infty\) | 1,059 | 3 | 0 | 5 | 3 | 0.045 | 0.044 | 0.212 | 0.045 |
| 500 | 30 | \(\infty\) | 4,152 | 0 | 0 | 0 | 0 | 0.260 | 0.273 | 1.659 | 0.261 |
| 1,000 | 50 | \(\infty\) | 9,961 | 0 | 0 | 0 | 0 | 1.107 | 1.074 | 10.584 | 1.095 |
| 1,000 | 20 | 2 | 514 | 32 | 10 | 10 | 9 | 0.185 | 0.188 | 0.378 | 0.189 |
| 2,000 | 50 | 2 | 378 | 955 | 178 | 50 | 50 | 0.735 | 0.736 | 2.805 | 0.740 |

Two regimes are visible. With \(\Delta=\infty\) the continuation graph is dense (9,961 arcs for 1,000 events, \(|V|=50\)) and the exact actor computation is dominated by the \(\lvert\mathcal{V}\rvert^2\) removals: 10.584 s versus 1.107 s for event cuts. With \(\Delta=2\) the arc count collapses (378 arcs for 2,000 events) and all four algorithms are within a factor of four; the exact actor cut is 2.805 s for 2,000 events and 50 actors. The crossover is the practical message: the cost of temporal biconnectivity is governed by the number of *continuations*, not by the number of events.

**Table 12. Incremental dominators vs recomputation, `scripts/06_incremental_benchmark.py`.** All rows have `final_cuts_match: true`.

| \(N\) | \(\lvert\mathcal{V}\rvert\) | \(\Delta\) | Arcs | Incremental (s) | Recompute (s) | Speedup |
|---:|---:|---|---:|---:|---:|---:|
| 200 | 20 | \(\infty\) | 1,006 | 0.0010 | 0.1585 | 161.5× |
| 500 | 30 | \(\infty\) | 4,147 | 0.0034 | 1.5945 | 465.4× |
| 1,000 | 50 | 2 | 98 | 0.0010 | 1.9080 | 1,886.3× |
| 1,000 | 20 | 0 | 54 | 0.0010 | 3.2227 | 3,200.6× |
| 2,000 | 50 | 1 | 126 | 0.0021 | 11.2842 | 5,385.7× |

The incremental structure is `tgbiconn/incremental.py::IncrementalDominators`. Appending an event in \((t,\mathrm{eid})\) order adds only incoming arcs and one sink arc, so the dominator tree changes only at the new event and at \(\omega_{\mathrm{head}(e)}\); insertions out of order are rejected. The speedup grows with the stream because recomputation is \(O(\lvert\mathcal{V}\rvert(N+M))\) per insertion while the incremental update is local. This is the one place where the implementation is asymptotically better than the naive pipeline, and it is the empirical support for the future-work direction in §8.

### 7.9 Ablations: what exists and what does not

**Table 13. Ablation inventory.**

| Ablation | Available? | Artifact | Verdict |
|---|---|---|---|
| \(\Delta\in\{1,2,5,\infty\}\) on S1 | script exists | `e2_delta_robustness.json` | **invalid**: the loop calls `t_hourglass(...)` with its default \(\Delta=\infty\) for every \(\Delta\); the four rows are the same experiment repeated. Reported as "100% at all \(\Delta\)" in the JSON, it is not evidence of \(\Delta\)-robustness. |
| Directed vs undirected T-WL | yes | `wl_search.json`, `wl_counterexample.json` | valid; same collision in both readings |
| `eid` tie-break on/off | yes | `wl_search.json` (`random_with_ties` vs `random_distinct_times_with_eid`) | valid; 1 ambiguous group \(\to\) 0 |
| Exact vs conservative actor cuts | yes | `actor_approximation.json` | valid; recall 0.76–0.79 |
| \(\Delta\) effect on arcs and runtime | yes | `scale_benchmark.json` | valid but confounded with \(N\) and \(\lvert\mathcal{V}\rvert\) |
| multiplicity 1 vs 2 (\(\kappa=1\) vs \(\kappa>1\)) | generator supports it | — | **not run** |
| \(\kappa\)-profile injection on/off | no | — | **not run** (no T-GD-WL implementation) |
| width / heads / layers sweep | no | — | **not run** |
| seed variance / error bars | no | — | **not run** (single seed per run) |
| TGN/TGAT vs MLP | no | — | **not run** (`dl/tgn.py` is a stub) |

The honest summary is that the repository contains **algorithmic** ablations (exact vs approximate, incremental vs recompute, directed vs undirected) but **no neural** ablation. The E2 experiment is the clearest cautionary case: a script that looks like a \(\Delta\) ablation but holds \(\Delta\) fixed. It is reported here only to document that the file exists and why it must not be cited.

### 7.10 Real-world benchmarks: not executed

No real dataset was downloaded. There is no link-prediction or node-classification result on Wikipedia, Reddit, MOOC, Enron, or UCI, and no temporal bridge-stratified evaluation. `plans/04_dados_e_experimentos.md` specifies the intended protocol (causal features only, splits by time, stratification by "bridge-like" edges computed from the past, identical budgets for all baselines), but none of it has been run. Any table with real-data numbers in this report would be fabricated, so there is none. This is the largest single gap between the present document and a conference submission.

### 7.11 Threats to validity

1. **Five test graphs.** Each test graph is 20 percentage points. The E1 numbers are screening signals, not estimates. The S9 result does not suffer from this problem: it is a statement about all weights, and the empirical part (0/10 and 0/20 on the training graphs) is consistent with it.
2. **Single seed, no error bars.** `split_graphs(seed=42)`, `torch.manual_seed(0)`. No variance is reported.
3. **Train-set early stopping.** `train_overfit` stops at training exact 1.0, which is appropriate for a memorization screen and inappropriate for a generalization claim. The validation split is unused.
4. **Hand-designed features.** The 20 actor and 19 event columns were designed by the author, not learned. Their causal correctness is tested (`snapshot` cutoff tests), but their coverage of the cut structure is not.
5. **No neural baselines.** The claim "T-WL-bounded architectures fail on S9" is proved for the invariant, not measured for TGN/TGAT/PINT.
6. **Timing.** Wall-clock, one machine, one run, Python. The ratios are informative; the absolute values are not portable.
7. **Hash collisions.** The WL analysis assumes the 8-byte BLAKE2b digest is injective. With \(O(10^5)\) hashed tuples the birthday probability is \(\approx 10^{-9}\), negligible, but the assumption is explicit.
8. **S9 is one pair.** The impossibility result is about that pair and the global task. It does not characterize the whole class of graphs on which T-WL fails; the random search suggests the pair-relative failure set is small when timestamps are distinct.

---

## 8. Conclusion and Future Work

### 8.1 What was established

This report extended the static biconnectivity programme of Zhang et al. (2024) to finite event streams and separated, carefully, what the repository proves from what it specifies.

**Theory.** Temporal reachability is directed, non-transitive, and window-dependent, so the static equivalence between "removal increases components", "every path passes through", and "block-cut tree" breaks. The correct temporal analogue of a cut vertex is a **group dominator**: removing an actor removes the set \(S_v\) of its incident events, and the multiplicity \(\kappa_v(s,w)\) measures how many of them are necessary. The canonical event DAG \(D_{ev}^{s}\) turns events into nodes, transitions into arcs, and actor cuts into group cuts; the path-correspondence (Lemma 1) and removal-correspondence (Lemma 2) lemmas make the translation exact, and the static reduction T1 recovers the classical cut vertex as the degenerate case. The per-pair monotonicity of \(\kappa\) (Lemma 8) and the global non-monotonicity (T5b) explain why "is a cut" is a property of \((W,\Delta)\), not of the actor.

**Expressivity.** The implemented temporal WL collides on S9 for every round 0–6, in both directed and undirected readings, with corresponding node colours equal, while the global actor-cut sets are \(\varnothing\) and \(\mathcal{V}\) (Theorem 1). The collision has a short structural proof, not just a computation: both graphs are 2-regular, and the timestamps are assigned so that every actor sees the same multiset of (neighbour class, time) messages at every round. Consequently any architecture whose graph-level output is a function of the T-WL colour multiset cannot decide the global task on this pair (Corollary 1.1). The repair is T-GD-WL\(^{\kappa}\), whose pairwise refinement carries the causal profile; Theorem 2 shows that equal pair colours (with discrete stable colouring) preserve actor, event, and transition cut status, Corollary 2.1 shows that it separates S9, Theorem 3 gives the conditional block-cut statement, and Proposition 4 bounds it by temporal 2-FWL plus a transitive-closure and min-cut oracle.

**Neural analysis.** The trained model is not a TGN: it is `ActorEventMLP`, two independent MLPs on 20 causal actor features and 19 causal event features, with no aggregation, memory, or attention. Proposition 5 proves that its global feature map collides on S9 — the actor array is identical under the bijection and the event features are equal as a multiset — so exact graph-level accuracy on the pair is 0 for *every* parameter setting. This converts the 0.0 in `e1_global_s9.json` and `dl_overfit_s9_global.json` from a puzzling optimization failure into a consequence of the representation. The pair task, where the features depend on \((s,w)\), reaches 0.80 exact accuracy on 5 held-out graphs, which is the expected asymmetry between P2 and P1.

**Empirics.** The core library is verified: 360 tests, 3,084 randomized differential checks, 6,012 feature/\(\kappa\) checks, 4,851 incremental-dominator checks, all with zero failures. The conservative approximation has recall 0.76–0.79 and misses exactly the group cuts. The scale benchmark shows the cost is governed by continuation arcs: with \(\Delta=\infty\), 1,000 events and 50 actors produce 9,961 arcs and 10.6 s for exact actor cuts; with \(\Delta=2\), 2,000 events produce 378 arcs and 2.8 s. Incremental dominators give 161×–5,386× speedups with identical final cuts.

### 8.2 What was not established

The document is explicit about its gaps, and they are the agenda.

1. **A temporal block-cut tree does not exist in this repository.** Definitions 3.1–3.3 are candidates; whether the bipartite block-cut graph is a tree, and whether it is unique, is open (N1). Theorem 3 is conditional for exactly this reason. A temporal Menger theorem (N2) and the vertex-disjoint vs event-disjoint choice (N14) are prerequisites.
2. **Distance-only expressivity is open.** T-GD-WL\(^{\kappa}\) is sufficient *by construction*, because \(\kappa\) is the cut oracle. Whether \((\delta,\lambda,\eta)\) alone separates the same pairs is not known; the static analogy (SPD-WL vs RD-WL) suggests it does not, and the repository has no temporal resistance distance. The plans' C3 is the candidate counterexample and it is unverified.
3. **T-GD-WL is specified, not implemented.** The profile primitives exist; the refinement loop does not. No neural model in the repository consumes \(D_T\), so Theorem 6 is a statement about a design, and its exactness direction is conditional on an implementation that does not exist.
4. **No real data, no neural baselines, no valid neural ablation.** The E2 file is not a \(\Delta\) ablation; the validation split is unused; there is one seed.
5. **The upper bound needs an oracle.** Proposition 4 bounds T-GD-WL\(^{\kappa}\) by 2-FWL *plus* transitive closure and min-cut. Plain temporal 2-FWL is not known to suffice, and this is a genuine difference from the static theory: temporal biconnectivity is not first-order.

### 8.3 Future work

**T1 — Define the temporal block-cut tree.** Start from the group-cut structure: an actor is a set of events, so the natural incidence object is a bipartite graph between *cut actors* and *maximal temporal blocks* (sets of events lying on some family of pairwise alternative paths). The first obligation is a temporal Menger theorem with an explicit disjointness convention; the second is a counterexample hunt for uniqueness. The dominator tree \(T_s\) is the implemented proxy and should be related to the block-cut structure formally, not by analogy.

**T2 — Distance-only T-GD-WL.** Either prove that \((\delta,\lambda,\eta)\) separates all cut pairs, or exhibit a pair with equal distance profiles and different \(\kappa\). The S9 pair is separated by distances alone? — this is checkable and should be the first experiment: compute \((\delta,\lambda,\eta)\) for S9 and see whether the profiles differ. If they do, S9 does not settle the question; a dedicated search is needed.

**T3 — Implement T-GD-WL\(^{\kappa}\) and the TGN of §6.3.** The pieces exist: `features.earliest_arrival`, `latest_departure`, `dominance_features`, `kappa_table`, and the causal `snapshot`. The missing piece is the refinement loop and the \(\psi_1,\psi_2\) injection. The first milestone is to reproduce the S9 separation with a learned model, the second to test whether the profile helps on pair-relative instances where T-WL already succeeds.

**T4 — Real benchmarks with bridge stratification.** Follow `plans/04`: temporal link prediction on Wikipedia/Reddit/MOOC/Enron, with test edges stratified by whether they are temporal bridges computed from the past only. The scientific question is not "higher AUC" but "is the gain concentrated on bridge-like edges?", which is the temporal analogue of the static biconnectivity story.

**T5 — Sub-quadratic maintenance.** The exact actor cut is \(O(\lvert\mathcal{V}\rvert^2(N+M))\); the profile tensor is \(O(\lvert\mathcal{V}\rvert^2(N+\lvert\mathcal{V}\rvert))\). Incremental dominators already give a local update for a single source. The open problem is to maintain the *group* cut structure, and the \(\kappa\) values, under insertion and deletion, in \(o(n^2)\) per event. Deletion is the hard case: the current `IncrementalDominators` rejects out-of-order insertion and has no deletion.

**T6 — Temporal \(k\)-connectivity.** The present work is \(k=1\) (cuts) plus the multiplicity \(\kappa\), which is a min-cut size for a fixed actor. A genuine temporal \(k\)-connectivity would ask for \(k\) vertex-disjoint or event-disjoint time-respecting paths, which requires the temporal Menger theorem of T1 and a flow formulation on the event DAG. This is the natural next layer of the hierarchy, and the \(\kappa\)-flow code is its \(k=1\) special case.

### 8.4 Closing remark

The most useful result in this repository is negative and cheap to state: a temporal 1-WL refinement, and every architecture bounded by it, cannot see the difference between two temporal triangles and a temporal 6-cycle, even though one has no cut vertex and the other has six. The most useful positive result is that the obstruction is a *group* phenomenon — an actor is a set of events, and the right question is how many of them are necessary — which is why the fix is a profile and not a deeper local aggregation. Everything else in this report is either a verification of that pair of claims or an honest inventory of what it would take to turn them into a full paper.

---

## Appendix A. Proof details

### A.1 The S9 collision, proved by refinement rather than by computation

Theorem 1 is stated as a finite computation because that is how it is verified. The structural proof is short and worth recording, because it explains *why* no number of rounds helps.

Write the undirected S9 graphs with the timestamped incidence from Construction 4.1. In each graph every actor has exactly two incident events, at two of the times \(\{1,2,3\}\). Classify actors by their incident-time set:

\[
X=\{2,3\},\qquad Y=\{1,3\},\qquad Z=\{1,2\}.
\]

In \(\mathcal{G}_{\triangle}\): \(u_1,u_2\in X\), \(v_1,v_2\in Y\), \(w_1,w_2\in Z\).
In \(\mathcal{G}_{\mathrm{cyc}}\): \(u_1',u_2'\in X\), \(v_1',v_2'\in Y\), \(w_1',w_2'\in Z\).

Round 1. The message of an actor is the multiset of (neighbour colour, time) pairs. Reading Construction 4.1:

| actor | messages | actor | messages |
|---|---|---|---|
| \(u_1\) | \(\{(Y,3),(Z,2)\}\) | \(u_1'\) | \(\{(Z,2),(Y,3)\}\) |
| \(v_1\) | \(\{(X,3),(Z,1)\}\) | \(v_1'\) | \(\{(Z,1),(X,3)\}\) |
| \(w_1\) | \(\{(X,2),(Y,1)\}\) | \(w_1'\) | \(\{(X,2),(Y,1)\}\) |

The multisets are equal under \(\varphi\), and the same holds for the second triangle/arc. Since the initial colours are constant (no source/target), the round-1 colours satisfy \(\chi^{(1)}_{\triangle}(v)=\chi^{(1)}_{\mathrm{cyc}}(\varphi(v))\) for all six actors, and the colour classes are exactly \(X,Y,Z\) in both graphs.

Induction. Suppose round \(l\) satisfies the correspondence and its classes are \(X,Y,Z\) in both graphs. The round-\((l+1)\) message of \(v\) is the multiset of (class of neighbour, time) over the two incident events. The table above shows that this multiset is the same for \(v\) and \(\varphi(v)\), because \(\varphi\) preserves the class and the incident times. Hence the round-\((l+1)\) colours correspond. By induction, the stable colouring corresponds, so the signatures are equal for every \(l\). \(\square\)

This also shows the precise sense in which S9 is a *local* collision: the two graphs are locally identical at every radius, and the difference is the global cycle, which 1-WL cannot count. The argument uses only the incidence times, not the hash, so it is independent of the digest.

### A.2 Why the cut labels differ

For the cycle, the oracle finds the witness pair \((w_1',u_2')\) (indices 1 and 3) with

\[
\text{actor cuts}=\{v_1'\},\qquad
\text{event cuts}=\{e_1,e_2\},\qquad
\text{transition cuts}=\{(e_1,e_2)\},
\]

where \(e_1=(w_1',v_1',1)\) and \(e_2=(v_1',u_2',3)\). The only time-respecting route from \(w_1'\) to \(u_2'\) is \(w_1'\xrightarrow{e_1}v_1'\xrightarrow{e_2}u_2'\): the alternative around the other side would need \(u_1'\to v_2'\) at 3 and then \(v_2'\to w_2'\) at 1, which goes backwards in time. Hence the continuation at \(v_1'\) is unavoidable and \(\kappa_{v_1'}=1\).

In the triangles, every reachable pair has two compatible routes. For the pair \((w_1,u_1)\), the direct event \((w_1,u_1,2)\) and the two-event route \((w_1,v_1,1),(v_1,u_1,3)\) are both time-respecting; the internal actor \(v_1\) is therefore not necessary, and by symmetry no internal actor is. The oracle reports 12 reachable ordered pairs and an empty actor-cut set. The difference is not a counting artefact: it is the presence of a temporally compatible alternative path.

### A.3 Lemma 8 (monotonicity of \(\kappa\))

Fix \((u,w)\) and \(W_1\subseteq W_2\). Every time-respecting path in \(W_1\) is a time-respecting path in \(W_2\), so \(\mathcal{P}_{W_1}(u,w)\subseteq\mathcal{P}_{W_2}(u,w)\). Let \(A\) be a hitting set for \(\mathcal{P}_{W_2}(u,w)\), i.e. \(A\cap P\neq\varnothing\) for every \(P\in\mathcal{P}_{W_2}\). Then \(A\) hits every path of the smaller family, so \(A\) is feasible for \(W_1\). Taking the minimum over a larger feasible family can only decrease the value, hence \(\kappa^{W_1}\le\kappa^{W_2}\). The indicator \([\kappa<\infty]\) is therefore non-increasing in \(W\). \(\square\)

The global statement is different because the *pair set* also grows: a new pair can have a cut that no old pair had (R8b), and an old cut can be bypassed (R8a). T5(b) records both directions.

### A.4 Theorem 6(b): the construction

Given a finite temporal graph and the stable T-GD-WL\(^{\kappa}\) colouring, build the TGN as follows. (i) Set the message MLP to be injective on the finite set of tuples \((h_u,h_v,x_e,\Phi(\Delta t_u),\Phi(\Delta t_v))\) that occur; a two-layer MLP with width \(\ge\) the number of tuples realizes an injection (Xu et al., 2019, Lemma 5). (ii) Use attention with \(\lvert\mathcal{V}\rvert\) heads and one-hot queries/keys so that the attention weights can select any neighbour, and add \(\psi_1(D_T(v,u))\) as a bias; with enough heads the softmax can realize any weighting on the finite neighbour set. (iii) Set the GRU to the identity gate configuration that copies the aggregated message, and the output MLP to decode the colour. The resulting network computes, by induction on rounds, the same partition as the refinement; a readout that is injective on colours then recovers the label. This is the standard "GNN as WL" construction with the profile as an extra input, and it is the reason the theorem is stated as an equivalence rather than a bound. The construction is not implemented. \(\square\)

### A.5 Proposition 4: simulation detail

Temporal 2-FWL colours ordered pairs of the temporal incidence structure. Add a unary relation for "is actor", "is event", and binary relations \(\mathrm{tail}(e)=u\), \(\mathrm{head}(e)=v\), \(\mathcal{T}(e)=t\), plus the total order \(\prec\). The profile \(D_T(v,u)\) is computed by an oracle call, not by the refinement: \(\delta,\lambda\) by a forward/backward scan of the DAG, \(\mathsf{Dom}\) by dominator sets, \(\kappa\) by min-cut. Given the profile as a colour component, each T-GD-WL round aggregates over \(z\) the pair colours \((v,z)\) and \((z,u)\) and the profile label; this is exactly a 2-FWL aggregation with the profile attached. The induction is on rounds and uses the fact that the 2-FWL colour of \((v,u)\) determines the multiset of pairs \((v,z),(z,u)\). Without the oracle, \(\delta\) and \(\kappa\) are not first-order definable (reachability is a transitive-closure property; min-cut is a counting/optimization property), which is why the bound is stated with TC and min-cut. \(\square\)

### A.6 The witness values for Proposition 5

The verification prints, for the global task on seeds 0 (triangles) and 1 (cycle):

```
perm = [BIJECTION[i] for i in range(6)] = [0, 2, 1, 3, 5, 4]
np.array_equal(actor_x(triangles), actor_x(cycle)[perm])      -> True
np.array_equal(np.sort(event_x(triangles), axis=0),
               np.sort(event_x(cycle), axis=0))               -> True
```

Without the permutation the arrays differ (`max|Δ| = 0.5` for actors, `0.1667` for events), which is the point: the collision is *up to the graph isomorphism*, exactly as a WL collision must be. The actor array for the triangles is

```
[[0,0,1.099,1.099,1.609,1.099,1.099,0.667,0.75, 0,0,0,0,1,0,1.946,0,0,1,0],
 [0,0,1.099,1.099,1.609,1.099,1.099,0.5,  0.75, 0,0,0,0,1,0,1.946,0,0,1,0],
 [0,0,1.099,1.099,1.609,1.099,1.099,0.5,  0.667,0.5,0,0,0,1,0,1.946,0,0,1,0],
 ...]
```

and the permuted cycle array is identical row by row. The columns are those of `ACTOR_COLUMNS`; the three distinct rows are the three orbit representatives \(X,Y,Z\) of Appendix A.1. This is the numerical shadow of the refinement proof: the feature map sees exactly the local profile that 1-WL sees, and nothing else.

## Appendix B. Reproduction

From the repository root, with the Python 3.12 environment:

```
.\venv312\Scripts\python.exe -m pytest -q

.\venv312\Scripts\python.exe scripts\01_verify_examples.py
.\venv312\Scripts\python.exe scripts\02_random_checks.py
.\venv312\Scripts\python.exe scripts\03_scale_benchmark.py
.\venv312\Scripts\python.exe scripts\04_approximation_error.py
.\venv312\Scripts\python.exe scripts\05_incremental_check.py
.\venv312\Scripts\python.exe scripts\06_incremental_benchmark.py
.\venv312\Scripts\python.exe scripts\08_features_check.py
.\venv312\Scripts\python.exe scripts\10_overfit_baseline.py
.\venv312\Scripts\python.exe scripts\11_wl_search.py
.\venv312\Scripts\python.exe scripts\12_wl_counterexample.py
.\venv312\Scripts\python.exe scripts\13_overfit_s9_global.py
.\venv312\Scripts\python.exe scripts\14_e1_global_s9.py
.\venv312\Scripts\python.exe scripts\15_e1_evaluation.py
.\venv312\Scripts\python.exe scripts\16_consolidate_e1.py
```

The neural scripts (10, 13, 14, 15) require PyTorch and overwrite their JSONs deterministically given the fixed seeds; the timings in `results/raw/` are machine-dependent and are not expected to reproduce exactly. The WL collision and the feature collision of Proposition 5 can be re-checked in one line each:

```
.\venv312\Scripts\python.exe -c "from tgbiconn import synthetic; from dl.temporal_wl import wl_signature; a=synthetic.generate('S9',0).stream; b=synthetic.generate('S9',1).stream; print(wl_signature(a,rounds=6,directed=True)==wl_signature(b,rounds=6,directed=True))"
```

```
.\venv312\Scripts\python.exe -c "import numpy as np; from tgbiconn import synthetic; from dl.data import build_sample; from dl.counterexample import BIJECTION; a=build_sample(synthetic.generate('S9',0),'global'); b=build_sample(synthetic.generate('S9',1),'global'); p=[BIJECTION[i] for i in range(6)]; print(np.array_equal(a.actor_x,b.actor_x[p]), np.array_equal(np.sort(a.event_x,axis=0),np.sort(b.event_x,axis=0)))"
```

Both print `True`.

## Appendix C. File map

| Concept | File / symbol |
|---|---|
| Event stream, canonical order, hash | `tgbiconn/temporal_graph.py::Event`, `EventStream` |
| Continuation arcs | `tgbiconn/expansion.py::continuation_arcs`, `successor_lists` |
| Event DAG, dominators | `tgbiconn/dominators.py::build_dag`, `immediate_dominators`, `source_cuts`, `event_cuts`, `transition_cuts` |
| Removal oracle | `tgbiconn/oracle.py::pair_cuts`, `actor_cuts`, `event_cuts`, `transition_cuts`, `kappa`, `trivial_event_cuts` |
| Exact and conservative actor cuts | `tgbiconn/biconnectivity.py::exact_actor_cuts`, `conservative_actor_cuts` |
| Distances, dominance, criticality, \(\kappa\)-flow | `tgbiconn/features.py::earliest_arrival`, `latest_departure`, `dominance_features`, `criticality_scores`, `kappa_flow`, `kappa_table` |
| Incremental dominators | `tgbiconn/incremental.py::IncrementalDominators` |
| Memo cases R1–R10 | `tgbiconn/examples.py` |
| Synthetic families S1/S2/S4/S5/S9 | `tgbiconn/synthetic.py::t_hourglass`, `t_cycle`, `t_chain`, `t_diamond`, `t_counterexample`, `generate` |
| Temporal WL (T-WL) | `dl/temporal_wl.py::initial_colors`, `refine`, `wl_colors`, `wl_signature` |
| S9 construction and bijection | `dl/counterexample.py::two_triangles`, `six_cycle`, `BIJECTION`, `global_cuts`, `report` |
| Causal features | `dl/features.py::ACTOR_COLUMNS`, `EVENT_COLUMNS`, `snapshot`, `actor_features`, `event_features` |
| Dataset and split | `dl/data.py::GraphSample`, `build_sample`, `pad_batch`, `split_graphs`, `check_no_overlap` |
| Trained model | `dl/models.py::ActorEventMLP` |
| TGN stub (unused) | `dl/tgn.py::TemporalMessagePassing` |
| Training loop | `dl/train.py::train_overfit`, `predict`, `TrainState` |
| Metrics | `dl/metrics.py::masked_bce`, `binary_f1`, `exact_graph_correct` |
| Formal memo | `docs/definitions.md` |
| Plans | `plans/01_fundamentacao_teorica.md`, `02_algoritmos_e_complexidade.md`, `04_dados_e_experimentos.md` |

## Appendix D. Status table

| Claim | Where | Status | Evidence |
|---|---|---|---|
| A1–A4 actor cuts, B1 event cuts, B2 transition cuts | §3.4 | [D] definitions, [V] labels | `examples_R1_R10.json`, `random_checks.json` |
| A1 \(\Leftrightarrow\) A2 \(\Leftrightarrow\) A3 | §3.4 | [P] | proofs; oracle agreement |
| Lemma 1 (path correspondence) | §3.3 | [P/V] | `idom_vs_networkx` 1,384 |
| Lemma 2 (removal correspondence) | §3.3 | [P/V] | `random_checks` 400 per cut type |
| T1 (static reduction) | §3.5 | [P/V] | 100 articulation-point checks |
| T3 (event vs bridge), T4 (transition arc) | §3.5 | [P/V] | R5, R7; `examples_R1_R10.json` |
| T5 (monotonicity) | §3.5 | [P/V] | R8a/R8b windows |
| T6 (group cut) | §3.5 | [P/C] | proof sketch + exact/approximate gap |
| Lemma 8 (\(\kappa\) monotone per pair) | §5.4 | [P] | proof |
| Theorem 1 (S9 T-WL collision) | §4.3 | [V/P] | `wl_counterexample.json`; Appendix A.1 |
| Corollary 1.1 (impossibility) | §4.3 | [P] | consequence of Theorem 1 |
| Theorem 2 (cut expressivity of T-GD-WL\(^{\kappa}\)) | §5.5 | [P] | proof; profile primitives [I] |
| Corollary 2.1 (separates S9) | §5.5 | [P/V] | oracle labels |
| Theorem 3 (conditional block-cut) | §5.6 | [P/C] | conditional on N1 |
| Proposition 4 (2-FWL+TC bound) | §5.7 | [P/C] | proof sketch |
| Proposition 5 (feature collision) | §6.2 | [P/V] | Appendix A.6 |
| Theorem 6 (neural equivalence) | §6.4 | [P/C] | (a) [P], (b) conditional [C], (c) [P/V] |
| T-GD-WL\(^{\kappa}\) algorithm | §5.3 | [D] | primitives [I], loop not wired |
| TGN with \(\Phi\), \(\psi_1\), \(\psi_2\) | §6.3 | [D] | `dl/tgn.py` is a stub |
| E1-pair 0.80, E1-global 0.20 | §7.4 | [V] | `e1_*_evaluation.json` |
| S9 global 0.0 | §7.5 | [V] | `e1_global_s9.json`, `dl_overfit_s9_global.json` |
| WL random search 1 ambiguous group | §7.6 | [V] | `wl_search.json` |
| Core checks 3,084 / 6,012 / 4,851 | §7.7 | [V] | the three check JSONs |
| Conservative recall 0.76–0.79 | §7.7 | [V] | `actor_approximation.json` |
| Scale and incremental timings | §7.8 | [V] | `results/raw/*.json` |
| E2 \(\Delta\) ablation | §7.9 | **invalid** | `e2_delta_robustness.json` |
| Real-world benchmarks | §7.10 | **absent** | — |
| Temporal block-cut tree | §3.6, §8.3 | [C] N1 | — |
| Distance-only T-GD-WL | §5.5, §8.3 | [C] | — |


