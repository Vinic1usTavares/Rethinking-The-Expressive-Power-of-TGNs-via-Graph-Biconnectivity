# Sumário Executivo e Relatório Síntese — Rethinking The Expressive Power of TGNs via Graph Biconnectivity

Este documento consolida os resultados teóricos e empíricos obtidos no projeto de mestrado sobre biconectividade temporal em Redes Neurais em Grafos Temporais (TGNs).

## 1. Visão Geral do Projeto
O objetivo central foi investigar a expressividade de TGNs na tarefa de biconectividade temporal (cortes de atores, eventos e transições sob o modelo de espera $\delta$). Sob o regime de **teste justo (B)**, o modelo opera estritamente com informações causais e de stream, sem acesso direto a oráculos ou rótulos futuros.

## 2. Componentes Desenvolvidos e Validados
- **Núcleo Algorítmico (`tgbiconn/`)**:
  - Implementação completa dos operadores R1 a R10, árvores de dominadores temporais, cortes de ator/evento/transição e cálculo de criticidade e $\kappa$ por fluxo.
  - Otimizações incrementais e visualizações interativas em HTML.
- **Teoria de Expressividade e WL (`dl/temporal_wl.py`, `dl/counterexample.py`)**:
  - Estudo rigoroso do teste de Weisfeiler-Lehman temporal não-dirigido.
  - Análise formal e validação do contraexemplo da **Figura S4 de Souza et al. (2022)** (Família S9: dois triângulos temporais disjuntos vs ciclo de 6).
- **Camada Neural e Experimentos (`dl/` e `scripts/`)**:
  - Geração de instâncias sintéticas estritas (`S1`, `S2`, `S4`, `S5`, `S9`).
  - **E1 (120 grafos × 5 seeds)**: S1/S2/S4 com 20 estruturas cada e split
    14/3/3; S5 e S9 com hold-out 2-fold por mecanismo/lado; S9 reportado à
    parte. Acurácia exata graph-level no agregado sem S9: **47,9%** no E1-pair
    (IC95% 46,7–49,1%) e **27,4%** no E1-global (IC95% 25,8–29,0%). Por família
    (pair/global): S1 100%/16,7%, S2 100%/56,7%, S4 96,7%/100%, S5 2,0%/0,0%.
    S9 fica em 0,0% nos dois lados e nas duas tarefas. O S5 é a limitação
    principal: `order` usa Δ=∞ e `delta` usa Δ=2, então o hold-out estrito
    mistura transferência de mecanismo com mudança de Δ.
  - **E6 (robustez a Δ)**: 40 grafos (S1/S2/S4/S5, 10 seeds por família),
    $\Delta \in \{0, 1, 2, 5, \infty\}$, split treino/teste disjunto e 3 seeds
    de modelo. No subconjunto com ao menos um corte, a acurácia exata e o F1 de
    ator e de evento são 100% em todos os Δ com cortes; $\Delta = 0$ não tem
    cortes positivos e é um caso trivial. Em Δ = 5 e Δ = ∞ a acurácia em todos
    os grafos cai para 87,5% por um falso positivo em um grafo sem cortes.
    Resultado em `results/metrics/e6_delta_robustness.json`.
  - **Figuras de E1**: cinco figuras em `results/figures/` (PNG 300 dpi e PDF),
    geradas por `scripts/18_e1_figures.py` apenas a partir dos JSONs.

## 3. Conclusão Principal para a Tese
O **MLP sobre features causais** (sem message passing, e não uma TGN treinada)
resolve S1, S2 e S4 na tarefa relativa ao par (96,7–100%), mas cai no E1-global
(S1 16,7%, S2 56,7%, S4 100%), falha em S5 (2,0% pair, 0,0% global) e zera no
S9. Isso é consistente com a leitura de que features causais simples capturam
os gargalos plantados das famílias fáceis no par consultado, enquanto o
contraexemplo WL (S9) e a mudança de mecanismo em S5 não são resolvidos pelo
baseline. A limitação de expressividade de TGNs locais
continua sustentada pelo argumento do WL temporal e pelo contraexemplo S9, não
por uma TGN treinada: os números de E1 medem o **baseline causal**, não uma TGN.
Comparar TGN/TGAT/PINT, o teto oracle e a ablação com biconectividade fica para
a próxima etapa.

---
*Gerado automaticamente pelos scripts de consolidação em `results/metrics/`.*
