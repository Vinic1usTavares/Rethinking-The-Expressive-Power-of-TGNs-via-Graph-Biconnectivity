# Contexto de retomada — artigo de biconectividade temporal

Este arquivo é um **resumo de estado** para retomar o trabalho sem reler o PDF inteiro.
Ele descreve o que está implementado no repositório, o que é apenas proposto no artigo, os
números experimentais usados e o fluxo de compilação. O artigo em si está em
`paper/main.tex`; `references/temp.tex` é uma cópia byte-a-byte de segurança.

## 1. Arquivos principais

| Caminho | Papel |
|---|---|
| `paper/main.tex` | Manuscrito completo (42 páginas), 8 seções + Apêndices A–E. |
| `paper/references.bib` | Base BibTeX com 22 entradas; todas citadas. |
| `paper/main.pdf` | PDF compilado. |
| `paper/main.bbl` | Bibliografia gerada pelo BibTeX (não editar à mão). |
| `references/temp.tex` | Cópia de segurança idêntica a `paper/main.tex`. |
| `references/temp_context.md` | Este arquivo. |
| `docs/definitions.md` | Definições A1–A4/B1–B2, T1–T6, R1–R10, itens abertos N1–N14. |
| `plans/04_dados_e_experimentos.md` | Definições dos experimentos E1–E7. |

## 2. Fluxo de compilação (BibTeX)

A bibliografia **não** é mais um bloco `thebibliography` inline. O fim de `paper/main.tex` tem:

```latex
\bibliographystyle{plain}
\bibliography{references}
```

Compilar sempre a partir de `paper/`, nesta ordem:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

O passo `bibtex main` é obrigatório: sem ele o PDF mostra `[?]`. O estilo `plain` ordena
alfabeticamente por autor, então a **numeração das citações mudou** em relação à versão
manual antiga. Não há números `[n]` fixos no texto; todas as citações usam `\cite{chave}`.

### Numeração atual (estilo `plain`, 22 entradas)

| # | chave | # | chave |
|---|---|---|---|
| 1 | `ba2016layernorm` | 12 | `kingma2015adam` |
| 2 | `bu2019temporal` | 13 | `lengauer1979` |
| 3 | `cai1992` | 14 | `menger1927` |
| 4 | `cooper2001` | 15 | `paszke2019pytorch` |
| 5 | `clrs2009` | 16 | `rossi2020tgn` (TGN) |
| 6 | `dinic1970` | 17 | `souza2022pint` (PINT) |
| 7 | `grohe2017` | 18 | `velickovic2018gat` |
| 8 | `hagberg2008networkx` | 19 | `weisfeiler1968` |
| 9 | `harris2020numpy` | 20 | `xu2020tgat` (TGAT) |
| 10 | `holme2012` | 21 | `xu2019gin` (GIN) |
| 11 | `kazemi2020` | 22 | `zhang2024biconnectivity` (artigo base) |

Validação usada: 22 chaves citadas, 22 chaves no `.bib`, 0 faltando, 0 não citadas,
22 `\bibitem` no `main.bbl`.

## 3. Estrutura do artigo

1. Abstract
2. Introduction — apresenta uma **ordem parcial**, não uma escada linear.
3. Preliminares e biconectividade temporal (Definições 1–…).
4. Limitações das TGNs temporais existentes.
5. T-GD-WL (proposto).
6. Arquitetura e implementação (Temporal GD-Attention proposta).
7. Experimentos.
8. Conclusão e trabalhos futuros.
9. Apêndices A–E (provas, complexidade, detalhes experimentais, checagens).

## 4. Fidelidade ao repositório (distinção crucial)

### Implementado e verificado
- Grafo temporal, eventos, janelas: `tgbiconn/temporal_graph.py` (`EventStream`,
  ordenação por `(t, eid)`, rejeição de `eid` duplicado e self-loops).
- DAG de expansão: `tgbiconn/dominators.py` (`build_dag`).
- Dominadores imediatos e rótulos idom: `immediate_dominators`, `idom_labels`.
- Cortes de fonte/evento/transição: `source_cuts`, `event_cuts`, `transition_cuts`.
- Cortes de ator exatos: `tgbiconn/biconnectivity.py::exact_actor_cuts` (oráculo).
- Aproximação conservadora: `conservative_actor_cuts`.
- Fluxo κ: `tgbiconn/features.py` (`kappa_flow`, `kappa_table`, `_kappa_in_DAG`);
  oráculo `tgbiconn/oracle.py::kappa`.
- Features causais: `earliest_arrival`, `latest_departure`, `criticality_scores`.
- 1-WL temporal: `dl/temporal_wl.py`.
- Contraexemplo S9: `dl/counterexample.py` (`report`).
- Modelo treinado: `dl/models.py::ActorEventMLP`; treino em `dl/train.py`.
- Experimentos E1 e E6 (resultados em `results/metrics/`).
- 18.798 checagens determinísticas, 0 falhas; 409 testes em ~5,95 s.

### Proposto, NÃO implementado
- **T-GD-WL** (Algoritmo de refinamento) — definido no artigo, sem código.
- **Temporal GD-Attention** (Eq. de atualização) — definida no artigo, sem código.
- **TGN / TGAT** como baselines — `dl/tgn.py::TemporalMessagePassing.forward` retorna
  `torch.zeros(...)` (placeholder).
- **Experimentos com dados reais** — não executados.
- Tabela `tab:status` marca explicitamente as quatro últimas linhas como
  propostas/placeholder.

## 5. Teoria (correções importantes)

- A cadeia de idom é **completa para cortes de evento/transição**, mas **não** para cortes
  de ator. Cortes de ator exigem o perfil κ.
- κ_v(s,w) = número mínimo de eventos incidentes a v que separam (s,w); calculado por
  max-flow no DAG de expansão. κ=1 ⇔ existe evento incidente a v que é corte de evento.
- A aproximação conservadora é **sound** (todo corte reportado é corte de ator verdadeiro),
  mas **incompleta**: recall 0,7619–0,7889 contra o oráculo.
- A prova de S9 usa vizinhanças **tipadas**; φ **não** é isomorfismo de grafos.
- E1/S9 usa `variant = seed // 2`; a igualdade de features vale sob a bijeção ajustada
  `perm ∘ BIJECTION ∘ perm^{-1}`.
- A hierarquia é: corte de transição ⇒ corte de evento ⇒ corte de ator (se o evento é
  incidente a ator fora do par).

## 6. Números experimentais (não inventar outros)

### E1
- 120 grafos, hold-out 2-fold, 5 seeds, 2000 épocas, paciência 250, hidden 64, lr 1e-2,
  split seed 42.
- Acurácia exata: **47,9%** (par) e **27,4%** (global), excluindo S9.
- S9: **0,0%** no par (empírico: flags de source/target diferem), embora o S9 seja um
  contraexemplo de tarefa **global**.

### E6
- 40 grafos, Δ ∈ {0,1,2,5,∞}, 3 seeds.
- Δ=5 e Δ=∞ produzem rótulos idênticos.
- Desvios-padrão 0,0 nas três seeds para todas as entradas.

### E7 / incremental
- Speedup indicativo de ~160× a ~5.400× para 200–2.000 eventos; JSON bruto **não**
  versionado, medição de máquina de desenvolvimento — reportar como indicativo.
- 4.851 checagens de idom + 4.851 de cortes, 0 falhas.

## 7. Estado de compilação (última verificação)

- `pdflatex → bibtex → pdflatex → pdflatex`: todos com código de saída 0.
- PDF: **42 páginas**, 0 `??`, 0 `[?]`.
- 0 citações indefinidas, 0 referências indefinidas, 0 avisos de `hyperref`
  (“Token not allowed”) — títulos com `$\kappa$`/`$\Delta$` usam `\texorpdfstring`.
- Overfull restantes: 2,55 pt em uma linha e 0,65 pt em regras de tabela (invisíveis).
- 142 labels, 76 refs, 0 labels ausentes, 0 duplicados; delimitadores balanceados;
  apenas ASCII.

## 8. Convenções

- Artigo em **inglês**; documentação do repositório em **português**.
- Não afirmar que T-GD-WL, GD-Attention, TGN, TGAT ou experimentos reais foram executados.
- Citar nomes exatos de classes/arquivos/funções.
- Figuras e tabelas sempre referenciadas no texto.
- Tabelas largas: usar `p{}`/`\small`/`\tabcolsep` e `\allowbreak` em identificadores
  `\texttt` longos para evitar overfull.
