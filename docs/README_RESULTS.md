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
  - **E1 (piloto preliminar)**: os números antigos de E1-pair e E1-global vêm de
    15 grafos de treino, 5 de teste e uma única seed; **não devem ser citados
    como resultado final**. O E1 será refeito com 100 grafos × 5 seeds, split
    70/15/15 e S9 reportado à parte (ver
    `plans/04_dados_e_experimentos.md`).
  - **E6 (robustez a Δ)**: 40 grafos (S1/S2/S4/S5, 10 seeds por família),
    $\Delta \in \{0, 1, 2, 5, \infty\}$, split treino/teste disjunto e 3 seeds
    de modelo. No subconjunto com ao menos um corte, a acurácia exata e o F1 de
    ator e de evento são 100% em todos os Δ com cortes; $\Delta = 0$ não tem
    cortes positivos e é um caso trivial. Em Δ = 5 e Δ = ∞ a acurácia em todos
    os grafos cai para 87,5% por um falso positivo em um grafo sem cortes.
    Resultado em `results/metrics/e6_delta_robustness.json`.

## 3. Conclusão Principal para a Tese
No piloto atual, um **MLP sobre features causais** (sem message passing, e não
uma TGN treinada) resolve a tarefa relativa ao par e o subconjunto com cortes do
E6. A limitação de expressividade de TGNs locais continua sustentada pelo
argumento do WL temporal e pelo contraexemplo S9, não por uma TGN treinada; o
E1 refeito deve medir essa lacuna com o protocolo completo antes de qualquer
afirmação empírica mais forte.

---
*Gerado automaticamente pelos scripts de consolidação em `results/metrics/`.*
