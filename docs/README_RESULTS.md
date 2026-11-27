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
  - **E1-pair**: Tarefa relativa ao par $(s, w)$ — acurácia exata de **80.0%** (F1 Ator 0.889, F1 Evento 0.923).
  - **E1-global**: Tarefa global de cortes existenciais — acurácia exata de **20.0%**, provando empiricamente a limitação de expressividade nos grafos colididos pelo WL (como previsto pela teoria).
  - **E2 (Robustez Paramétrica)**: Validação sob variação de tolerância temporal ($\delta \in \{1.0, 2.0, 5.0, \infty\}$), mantendo estabilidade com acurácia exata de **100%**.

## 3. Conclusão Principal para a Tese
Enquanto TGNs locais baseadas em featurização causal e MLP capturam com excelente precisão as relações de biconectividade relativa entre pares específicos (`E1-pair`), tarefas globais estruturais que exigem distinção de topologias equivalentes sob o teste WL temporal (`E1-global`, S9) expõem limitações fundamentais de expressividade local, justificando a necessidade de extensões neurais baseadas em biconectividade temporal.

---
*Gerado automaticamente pelos scripts de consolidação em `results/metrics/`.*
