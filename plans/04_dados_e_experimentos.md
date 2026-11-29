# 04 — Dados e experimentos

**Objetivo:** validar a teoria em três frentes: (i) detecção exata em dados
sintéticos com gargalos plantados, (ii) ganho preditivo em benchmarks reais e
(iii) viabilidade computacional em streaming. O plano separa o que tem ground
truth do que é avaliação downstream.

**Status:** piloto sintético concluído (E1 e E6 rodados e versionados).
Gerador S1/S2/S4/S5/S9, features cortadas em `t_max`, baseline MLP e WL
temporal implementados. Nenhum dataset real baixado; TGN/TGAT/PINT ainda não
treinados.

---

## 0. Princípios

1. **Synthetic primeiro.** É onde o rótulo é exato e a hipótese pode ser testada
   sem confundir expressividade com ruído de dados.
2. **Real depois, com estratificação.** Em dados reais não há rótulo de corte;
   a avaliação é predição de links, estratificada por “arestas tipo ponte”
   computadas apenas com o passado.
3. **Mesmo orçamento para todos os baselines.** Mesmos splits, mesma busca de
   hiperparâmetros, mesmas seeds. Nada de “o baseline não foi tunado”.
4. **Sem vazamento temporal.** Features de um evento usam apenas eventos
   anteriores; o split é causal.
5. **Múltiplas seeds e intervalos de confiança.** Reportar média, desvio e IC;
   não escolher a melhor run.
6. **Eficiência medida.** Tempo por evento, memória e speedup entram na tabela
   principal.

---

## 1. Dados sintéticos

### 1.1 Famílias

| ID | Família | Construção | Rótulo positivo | Papel |
|---|---|---|---|---|
| S1 | `T-Hourglass` | Dois clusters densos ligados por uma única sequência de eventos/ator | Atores/eventos da ponte | Teste principal de corte de ator |
| S2 | `T-Cycle` | Dois clusters ligados por duas rotas temporalmente independentes | Nenhum (controle negativo) | Par com S1 |
| S3 | `T-Bowtie` | Dois subgrafos densos compartilhando um único ator | Ator compartilhado | Caso clássico de articulação |
| S4 | `T-Chain` | Caminho temporal `s → a → b → … → w` | Todos os atores internos | Sanidade; caso trivial |
| S5 | `T-Diamond` | Duas rotas `s → w`; uma bloqueada por `Δ` ou ordem temporal | Atores da rota única | Testa sensibilidade ao tempo |
| S6 | `T-Regular` | Grafos regulares com/sem corte, adaptados da Fig. 2(c,d) de Zhang et al. | Plantado | Caso difícil, análogo ao estático |
| S7 | `T-Edge` | Uma aresta/evento ponte entre dois subgrafos | Evento ponte | Tarefa de corte de evento |
| S8 | `T-Random` | Erdős–Rényi/Barabási–Albert + timestamps Poisson + gargalo plantado | Plantado | Escala e variabilidade |
| S9 | `T-Counterexample` | Pares do programa de impossibilidade (`01`, §6) | Corte em um, não no outro | Teste de expressividade |
| S10 | `T-Noise` | S1–S8 com jitter de timestamp, eventos espúrios e eventos faltantes | Herdado | Robustez |

### 1.2 Parâmetros

- `n` atores (10–1.000), `m` eventos (50–100.000).
- `Δ` (espera máxima): 0, 1, 10, ∞.
- Janela `W`: fração do tempo total (10%, 50%, 100%).
- Distribuição temporal: uniforme, Poisson, rajadas.
- Multiplicidade da ponte: 1 evento, 1 ator com vários eventos, 2 atores.
- Ruído: 0–20% de eventos espúrios; 0–20% de eventos removidos.
- Balanceamento: ~50% positivos/negativos; estratificar por dificuldade.

### 1.3 Ground truth

- **Por construção:** as famílias plantadas sabem quais atores/eventos são a
  ponte. Esse é o rótulo primário.
- **Por remoção exata:** para grafos pequenos (`N ≤ 100`), remover cada
  ator/evento e recomputar a alcançabilidade; comparar com o rótulo plantado.
  Divergência = bug no gerador ou na definição.
- **Por dominadores:** para cortes de evento, comparar com a árvore de
  dominadores; para cortes de ator, usar a versão exata em grafos pequenos.
- **Por certificado:** para cada positivo, guardar um par `(s,w)` que testemunha
  o corte; isso permite auditar o rótulo e alimentar a interpretabilidade.

### 1.4 Splits

- **Graph-level:** separar grafos em treino/validação/teste (70/15/15), com
  sementes fixas. O modelo precisa generalizar para grafos novos, não decorar
  um grafo.
- **Hard test:** subconjunto com `T-Regular`, `T-Counterexample`, ruído alto e
  janelas curtas. É o conjunto que separa métodos.
- **Easy test:** `T-Chain`, `T-Bowtie` sem ruído. Serve para sanidade, não para
  reivindicar SOTA.
- **Balanceamento:** garantir que cada família apareça em treino e teste; o
  hard test pode ter distribuição diferente, documentada.

### 1.5 Controles

- **Shuffle de timestamps:** embaralhar os tempos destruindo a ordem; espera-se
  queda grande. Se não cair, o modelo está usando só topologia.
- **Features aleatórias:** substituir distância/dominância por ruído; espera-se
  nenhum ganho.
- **Só topologia estática:** grafo subjacente + degree/betweenness estático;
  espera-se ficar abaixo do temporal.
- **Oráculo:** features verdadeiras de dominância; teto superior.
- **Sem ponte plantada:** controle negativo; o modelo não deve “achar” ponte
  onde não há.

### 1.6 Tamanho e custo

- Fase piloto: 1.000 grafos pequenos (`N ≤ 100`) para validar o pipeline.
- Fase principal: 10.000–100.000 grafos, variando família e dificuldade.
- O treino é barato (grafos pequenos); o gargalo é a geração e o rótulo exato.
  Paralelizar a geração; cachear em disco.

### 1.7 Piloto atual

- `tgbiconn/synthetic.py` gera S1, S2, S4 e S5; `planted` e `labels` batem com
  o oráculo por remoção em todos os parâmetros testados.
- `dl/` contém features por evento/ator cortadas em `t_max`, arrays com máscaras
  e split por grafo. O teste de vazamento compara dois streams com o mesmo
  prefixo e sufixos diferentes.
- Baseline MLP sem mensagens overfita 10 grafos: acurácia graph-level exata
  100% (101 épocas, F1 de ator e evento 1.0).
- WL temporal dirigido: a comparação T-Hourglass × T-Cycle na grade 1..3 não
  serve como C1, porque as duas famílias sempre diferem em `n` e `m`; a
  diferença de tamanho já separa as assinaturas. O par válido é o da Figura S4
  de Souza et al. (2022): dois triângulos temporais disjuntos × um ciclo de 6,
  com TCTs locais isomorfas e mesmo `n`/`m`.
- Nesse par, o WL não-dirigido (tempo estritamente crescente, eventos
  simultâneos em paralelo) colide em todas as rodadas 0..6 e as cores dos nós
  correspondentes são iguais. Os rótulos globais de corte de ator diferem:
  nenhum ator nos triângulos, todos os 6 no ciclo (`scripts/12` e
  `results/metrics/wl_counterexample.json`). É um limite de expressividade para
  a tarefa global “existe ator de corte?”, não para o par consultado.
- Em 2.700 grafos aleatórios com empates, 1 colisão; ela vem da ordem de `eid`
  entre eventos simultâneos, que o WL ignora. Com timestamps distintos, 0
  colisões em 4.305 grafos. Para a tarefa relativa ao par, os testes feitos não
  produziram colisão estrutural; a colisão estrutural aparece na tarefa global.

**Atualização (2026-11-28).** O piloto antigo de E1 (15 grafos de treino, 5 de
teste, uma seed) e o script `scripts/14_e1_global_s9.py` foram removidos. Os
JSONs `e1_pair_evaluation.json`, `e1_global_evaluation.json`,
`e1_consolidated_report.json` e `e1_runs.json` agora vêm do protocolo de 120
grafos × 5 seeds descrito em §4, gerados por `scripts/15` e `scripts/16`. O
mesmo vale para `e2_delta_robustness.json`, que foi renomeado e corrigido como
E6 (`e6_delta_robustness.json`, §4). Os números finais do E1 estão em §4.

---

## 2. Dados reais

### 2.1 Benchmarks de TGN

| Dataset | Atores (ordem) | Eventos (ordem) | Uso | Observação |
|---|---|---|---|---|
| Wikipedia | ~10^4 | ~10^5 | Link prediction transductivo | Conferir números na fonte (Rossi et al.) |
| Reddit | ~10^4 | ~10^5–10^6 | Link prediction transductivo | Maior; pode exigir subamostra no CPU |
| MOOC | ~10^4 | ~10^5–10^6 | Link prediction | Atores e cursos |
| LastFM | ~10^3 | ~10^6 | Link prediction | Muitos eventos por ator |

**Fonte:** código/dados de Rossi et al. (2020), licenças acadêmicas. O plano não
fixa números exatos porque eles devem ser lidos do manifesto baixado, não
copiados de memória.

### 2.2 SocioPatterns

- Contatos face-a-face, ~10^2 atores e ~10^4 eventos, licença aberta.
- Uso: estudo de caso interpretativo (E4). Comparar atores críticos com
  temporal betweenness e com a literatura de epidemiologia de contatos.
- Não é benchmark de link prediction; é análise qualitativa/estrutural.

### 2.3 Opcionais

- TGB (`tgbl-wiki`, `tgbl-review`): benchmarks mais recentes, se o tempo
  permitir.
- Bitcoin/email/DBLP: redes temporais com comunidades; úteis para
  interpretabilidade.
- Dados com ground truth de difusão (por exemplo, cascatas): permitem medir se
  o gargalo previsto interrompe a propagação.

### 2.4 Pré-processamento

- Ordenar por tempo; remover duplicatas exatas; mapear atores para inteiros.
- Construir o stream de treino/validação/teste por corte temporal 70/15/15.
- Negativos: amostragem aleatória e “histórica” (pares que existiram no passado
  mas não no futuro), reportar as duas.
- Features de evento: quando disponíveis, usar; quando não, one-hot/temporal.
- **Verificação de vazamento:** nenhum evento de validação/teste pode ter
  timestamp menor que o último de treino; features de um evento não podem usar
  eventos futuros.

---

## 3. Baselines

| Baseline | Papel | Implementação |
|---|---|---|
| TGN (Rossi et al.) | MP-TGN de referência | PyTorch/PyG ou reimplementação |
| TGAT (Xu et al.) | Atenção temporal local | Reimplementação/PyG |
| PINT (Souza et al.) | Baseline mais expressivo | Reimplementar; validar contra o artigo |
| TGN + earliest arrival | Isola distância temporal | TGN + feature |
| PINT + earliest arrival | Isola distância sobre PINT | PINT + feature |
| PINT + dominância | Isola dominância | PINT + feature |
| Temporal GD-Attention | Proposta | `tgbiconn` |
| Graphormer-GD estático | Lower bound estático | Zhang et al., em snapshot |
| Random features | Controle negativo | Ruído |
| Oracle features | Teto | Dominância verdadeira |

**Regra de justiça:** todos os modelos recebem o mesmo orçamento de
hiperparâmetros (número de trials), o mesmo split e as mesmas seeds. O tuning é
feito em validação; o teste é tocado uma vez.

---

## 4. Experimentos

### E1 — Detecção de gargalo em synthetic (probing task)

- **Tarefa:** classificar atores/eventos como corte ou não, com uma cabeça de
  classificação sobre embeddings.
- **Métrica primária:** acurácia **graph-level exata** — um grafo só conta como
  correto se todos os cortes forem identificados (protocolo de Zhang et al.,
  Tabela 2).
- **Métricas secundárias:** F1 de nó/evento, precisão, recall, AUROC.
- **Hipótese:** TGN/TGAT/PINT ficam abaixo de 100%; Temporal GD-Attention se
  aproxima do teto; o gap é maior no hard test.
- **Aceite:** proposta ≥ 95% no hard; baselines ≤ 80%; diferença significativa
  (IC 95% não sobreposto ou teste pareado).

**Protocolo executado (2026-11-28).** O piloto antigo (15 grafos de treino,
5 de teste, uma seed) foi substituído pelo E1 final, com:

- **120 grafos**: 20 estruturas distintas em S1, S2 e S4; 20 variantes em S5
  (10 `order` + 10 `delta`); 40 variantes em S9 (20 triângulos + 20 ciclos).
  A geração usa `synthetic.generate(..., profile="e1")`, que não altera o
  comportamento de `profile="default"` usado pelo E6.
- **S1/S2/S4**: `left`/`right` ∈ 1..5 (20 pares) e `length` ∈ 2..21; split
  por estrutura 14/3/3, igual nos dois folds.
- **S5/S9**: hold-out 2-fold por mecanismo/lado. O fold A treina em `order` e
  testa em `delta` (S5) e treina em triângulos e testa no ciclo (S9); o fold B
  inverte. As variantes temporais (`variant`) preservam o mecanismo/lado e os
  rótulos plantados, e a colisão WL é preservada no S9.
- **Validação**: apenas S1/S2/S4 (3 grafos por família, 9 no total) é usada
  para early stopping; S5/S9 não têm validação própria no fold. O teste de cada
  fold contém o mecanismo/lado nunca visto.
- **5 seeds de treino**; `train_model` com validação, paciência e restauração
  do melhor estado; teste tocado uma única vez ao final.
- **Duas tarefas**: E1-pair (par consultado) e E1-global (cortes existenciais).
  O S9 é reportado **à parte** do agregado, porque é o contraexemplo de
  expressividade e não deve contaminar a acurácia média. O S5 também é
  reportado por mecanismo, já que cada fold testa um mecanismo diferente.
- **Métricas**: acurácia exata graph-level, F1 de ator e de evento, média ±
  desvio e IC 95% entre seeds.
- **Baseline atual**: MLP sobre features causais, **sem message passing**. Os
  resultados não devem ser descritos como “TGN”; a limitação de TGNs continua
  sustentada pelo argumento do WL temporal, não por uma TGN treinada.
- **Aceite da disciplina**: pipeline reproduzível por um comando, teste
  intocado, S9 separado e todos os números com dispersão entre seeds.

**Por que hold-out em S5/S9.** S5 tem apenas dois mecanismos de bloqueio
(`order` e `delta`) e S9 tem apenas dois lados (triângulos e ciclo). Repetir
variantes no treino e no teste mediria interpolação, não generalização. O
hold-out 2-fold testa a regra em um mecanismo/lado nunca visto; o S9 é o
contraexemplo WL e, por isso, fica fora do agregado. Em S1/S2/S4, as 20
estruturas são parametrizadas de forma distinta e o split 14/3/3 garante que o
teste não repete o stream exato do treino.

**Resultados do E1 (2026-11-28).** Acurácia exata graph-level, média de 5 seeds
de modelo por fold (10 runs por tarefa), com IC 95% entre seeds. O agregado
exclui S9.

| Tarefa | Agregado sem S9 | IC 95% | S9 (fora do agregado) |
|---|---|---|---|
| E1-pair | 47,9% | 46,7–49,1% | 0,0% (triângulos 0,0%; ciclo 0,0%) |
| E1-global | 27,4% | 25,8–29,0% | 0,0% (triângulos 0,0%; ciclo 0,0%) |

Por família (exato, E1-pair / E1-global): S1 100% / 16,7%, S2 100% / 56,7%,
S4 96,7% / 100%, S5 2,0% / 0,0%, S9 0,0% / 0,0%. Por fold: pair A 48,4% e
B 47,4%; global A 26,3% e B 28,4%. F1 no agregado sem S9: pair ator 0,563 e
evento 0,340; global ator 0,956 e evento 0,551. O F1 de ator alto na tarefa
global reflete a predição majoritária de “corte”, não acerto exato.

O S5 é o ponto frágil: no bloco `order` a acurácia exata é 0,0% (n=5) e no
bloco `delta` é 4,0% (n=5); o F1 de ator no bloco `delta` chega a 0,94, mas o
grafo exato quase nunca é acertado. **Limitação do hold-out estrito de S5:**
`order` usa `Δ = ∞` e `delta` usa `Δ = 2`, então o fold A nunca vê `Δ` finito
no treino. O resultado mistura transferência de mecanismo com mudança do valor
de `Δ` e não isola a generalização de `order` para `delta`. Um diagnóstico
exploratório com `order` também em `Δ = 2` acertou S5 exato em 2 de 5 seeds
(1,0) e zerou nas outras 3; por isso não foi adotado como protocolo.

Artefatos: `results/metrics/e1_runs.json` (histórico e métricas por run),
`e1_pair_evaluation.json`, `e1_global_evaluation.json` e
`e1_consolidated_report.json`; figuras em `results/figures/` (§7).

### E2 — Ablações

- (a) Só earliest arrival vs. earliest arrival + dominância (paralelo a SPD-WL
  vs. SPD+RD de Zhang et al.).
- (b) Janela `W` e espera `Δ`.
- (c) Conjunto de fontes: todas, ativas em `t0`, amostradas (`k`).
- (d) Nível: evento vs. ator.
- (e) Incremental vs. recomputação (tempo e memória).
- (f) Funções de atenção `φ1, φ2`, número de cabeças/camadas.
- (g) Features estáticas vs. temporais.
- **Aceite:** remover dominância piora ≥ 10 pontos no hard; ambas as features
  são necessárias; incremental é idêntico e ≥ 5× mais rápido.

### E3 — Predição de links em benchmarks reais

- **Protocolo:** para cada evento de teste `(u,v,t)`, prever `v` dado `u,t`;
  negativos amostrados; AP e MRR (e ROC-AUC).
- **Settings:** transductivo e indutivo (atores nunca vistos no treino).
- **Estratificação por ponte:** calcular, usando apenas o passado, se o evento
  ou o ator é um corte temporal no momento do teste; separar as métricas em
  “ponte” e “não ponte”. É a análise que testa diretamente a hipótese.
- **Aceite:** sem regressão global; ganho significativo na strata de pontes em
  pelo menos um dataset; reportar todos os datasets, inclusive os negativos.

### E4 — Estudo de caso interpretativo (SocioPatterns)

- Comparar o top-k de atores críticos com temporal betweenness (Buß et al.) e
  com papéis de intermediação conhecidos.
- Métricas: overlação top-k, correlação de rankings, análise qualitativa de
  casos.
- **Aceite:** overlação acima do acaso (baseline: permutação); pelo menos um
  caso interpretável documentado.

### E5 — Eficiência e escala

- Tempo por evento, memória, speedup do incremental, custo de features.
- Comparar com PINT no mesmo hardware.
- **Aceite:** overhead ≤ 2× PINT por evento; speedup ≥ 5× sobre recomputação;
  memória `O(N+M)`.

### E6 — Robustez

- Jitter de timestamp (±ε), eventos espúrios, eventos faltantes, mudança de
  janela.
- Medir degradação de acurácia e de estabilidade dos cortes.
- **Aceite:** degradação graciosa; documentar o ponto de ruptura.

**Protocolo da disciplina (2026-11-28).** O script antigo
`scripts/17_e2_robustness.py` estava mal rotulado: chamava o experimento de E2
(que no plano são ablações), não variava `Δ` de fato e treinava/avaliava nos
mesmos grafos. Ele foi corrigido e renomeado para
`scripts/17_e6_robustness.py`:

- Quatro famílias (S1, S2, S4, S5), 10 seeds por família (40 grafos).
- `Δ ∈ {0, 1, 2, 5, ∞}`, com os rótulos recalculados pelo oráculo para cada
  valor (helper `relabel` em `tgbiconn/synthetic.py`).
- Split 70/15/15 por grafo (`split_graphs(seed=42)`), com as mesmas seeds de
  grafo em todos os `Δ`; treino + validação ajustam o modelo e o teste fica
  intocado.
- **3 seeds de modelo**; média ± desvio por `Δ`.
- Métricas: acurácia exata em todos os grafos de teste e no subconjunto com ao
  menos um corte (o caso sem cortes é trivial), F1 de ator e de evento.
- Saída em `results/metrics/e6_delta_robustness.json`; a figura
  `results/figures/e6_delta_robustness.png` fica para a etapa de figuras.
- **Aceite:** cada `Δ` altera os rótulos quando aplicável; nenhum grafo é usado
  em treino e teste; a degradação é reportada sem escolher a melhor seed.

### E7 — Controles negativos e sanidade

- Features aleatórias, dominância embaralhada, só topologia estática.
- Verificar que o modelo não aprende atalhos (por exemplo, grau do ator).
- **Aceite:** controles não superam a proposta; análise de importância de
  features coerente.

---

## 5. Métricas e estatística

- **Synthetic:** acurácia graph-level exata (primária), F1, AUROC.
- **Real:** AP, MRR, ROC-AUC; por dataset e por strata.
- **Eficiência:** eventos/s, segundos/época, memória de pico, speedup.
- **Estatística:** ≥ 5 seeds; média ± desvio; IC 95% (bootstrap ou t); teste de
  Wilcoxon pareado; correção de Holm–Bonferroni para múltiplas comparações;
  tamanho de efeito (Cliff's delta ou Cohen's d).
- **Não** reportar apenas a melhor seed; reportar todas as runs ou a distribuição.

---

## 6. Protocolo e fairness

- Mesmos splits para todos os modelos.
- Mesmo número de trials de hiperparâmetros; mesma política de early stopping.
- Tuning em validação; teste intocado até o final.
- Reportar variância entre seeds.
- Documentar qualquer subamostra (por exemplo, Reddit no CPU).
- Se um baseline não convergir, reportar e investigar; não descartar em
  silêncio.

---

## 7. Artefatos

```
results/
  metrics/
    e1_pair_evaluation.json
    e1_global_evaluation.json
    e1_consolidated_report.json
    e1_runs.json
    e6_delta_robustness.json
    ablations_e2.json          # futuro (E2 = ablações)
    real_e3.json               # futuro
    case_study_e4.json         # futuro
    efficiency_e5.json         # futuro
  figures/
    e1_accuracy_by_task.png
    e1_accuracy_by_task.pdf
    e1_accuracy_by_family.png
    e1_accuracy_by_family.pdf
    e1_f1_actor_event.png
    e1_f1_actor_event.pdf
    e1_training_curves.png
    e1_training_curves.pdf
    e1_s9_counterexample.png
    e1_s9_counterexample.pdf
    e6_delta_robustness.png    # futuro
    e6_delta_robustness.pdf    # futuro
configs/
  synthetic/*.yaml
  real/*.yaml
  ablations/*.yaml
```

**Figuras de E1 (disciplina).** Geradas e versionadas por
`scripts/18_e1_figures.py` (`.\venv312\Scripts\python.exe scripts\18_e1_figures.py`)
a partir apenas dos JSONs de E1, em PNG 300 dpi e PDF:

1. `e1_accuracy_by_task`: acurácia exata E1-pair × E1-global, com IC 95%.
2. `e1_accuracy_by_family`: acurácia por família × tarefa, com barras de erro;
   S9 em painel separado ou destacado.
3. `e1_f1_actor_event`: F1 de ator e de evento por tarefa.
4. `e1_training_curves`: loss e acurácia exata por época (média entre seeds,
   com faixa de desvio). As curvas usam treino/validação de S1/S2/S4; S5/S9
   não entram na validação e por isso não aparecem nelas.
5. `e1_s9_counterexample`: painel S9 (triângulos × ciclo) para a tarefa global,
   deixando explícito o 0% e a distribuição de predições.

Cada figura deve citar no rodapé o número de grafos, seeds e comando de
reprodução. Nenhum número pode ser digitado à mão.

Cada JSON contém: config hash, seed, commit, hardware, métricas por família/
dataset/strata, tempo, memória.

---

## 8. Critérios de aceite globais

- [ ] E1: baseline causal medido (47,9% pair, 27,4% global, S9 0%); falta
      comparar TGN/TGAT/PINT e o teto oracle.
- [ ] E2: dominância necessária; incremental idêntico e ≥ 5× mais rápido.
- [ ] E3: sem regressão; ganho na strata de pontes em ≥ 1 dataset.
- [ ] E4: overlação com betweenness acima do acaso; caso documentado.
- [ ] E5: overhead ≤ 2× PINT; memória O(N+M).
- [x] E6: degradação graciosa documentada (Δ=5/∞ cai para 87,5% por um falso
      positivo em grafo sem cortes).
- [ ] E7: controles negativos não vencem.
- [ ] Todos os resultados reproduzíveis por um comando em CPU (exceto treinos
      grandes, que podem exigir GPU em nuvem).

---

## 9. Riscos experimentais

| ID | Risco | Plano B |
|---|---|---|
| X1 | Nenhum ganho em dados reais | Publicar teoria + synthetic + caso de estudo; analisar a negativa |
| X2 | PINT difícil de reproduzir | Reimplementar com cuidado; comparar com números do artigo; se falhar, usar TGN/TGAT e declarar |
| X3 | Dados reais grandes para o hardware | Subamostrar por tempo/atores; reportar; usar GPU em nuvem |
| X4 | Labels sintéticos triviais | Aumentar dificuldade (regular graphs, ruído, janelas curtas); validar com oráculo |
| X5 | Vazamento temporal | Teste automatizado de split; auditoria de features |
| X6 | Variância alta entre seeds | Mais seeds; IC; análise de poder |
| X7 | Custo de geração/rótulo | Paralelizar; cachear; gerar sob demanda |
