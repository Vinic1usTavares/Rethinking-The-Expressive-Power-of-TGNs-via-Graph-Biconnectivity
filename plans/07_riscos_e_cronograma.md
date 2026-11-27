# 07 — Riscos e cronograma

**Objetivo:** tornar explícitos os riscos, os gatilhos de decisão e o plano B de
cada frente. Um projeto de disciplina atrasa quando o risco não tem dono nem
critério de corte.

**Status:** plano inicial, 2026-11-17. Revisar a cada fase.

---

## 0. Como ler este documento

- **Probabilidade/impacto:** baixa, média, alta.
- **Gatilho:** o sinal observável que dispara a ação.
- **Plano B:** o que fazer se o risco se materializar.
- **Dono:** quem decide (aluno, orientador, ambos).
- Não há datas neste documento. A ordem das fases está em `00_plano_geral.md`;
  o calendário real fica fora do repositório.

---

## 1. Registro de riscos

### R1 — A definição de corte de evento não reduz ao caso estático

| Campo | Conteúdo |
|---|---|
| Probabilidade | alta |
| Impacto | alto |
| Gatilho | T1 falha para o nível de evento; contraexemplo mostra que um evento é corte sem correspondência estática |
| Plano B | Adotar o **corte de ator como noção primária** (já previsto em `01`, T6); tratar o evento como análogo de aresta, não de vértice |
| Dono | ambos |

Esse risco é esperado. O memo já parte da hipótese de que o nível de ator é o
que se reduz; o nível de evento é uma noção temporal mais fina. O importante é
não vender a definição errada como “a” generalização.

### R2 — O temporal-WL é forte demais

| Campo | Conteúdo |
|---|---|
| Probabilidade | média |
| Impacto | alto |
| Gatilho | o WL separa os pares `T-Hourglass` × `T-Cycle` ou os contraexemplos de Zhang temporalizados |
| Plano B | Pivotar para “PINT + distância/dominância” e para um resultado de **expressividade relativa**: o que o WL vê e o que ainda falta. Não afirmar impossibilidade absoluta |
| Dono | ambos |

A auditoria de `01`, §6.1, existe para descobrir isso cedo, na fase de extensão,
não no fim do projeto.

**Status (2026-11-27):** a comparação 1:1 S1×S2 não era válida (tamanhos
diferentes). O par verificado da Figura S4 colide no WL e tem rótulos globais de
corte de ator diferentes. Plano B ativado para a tarefa global; a tarefa
relativa ao par continua sem contraexemplo estrutural nos testes feitos.

### R3 — All-sources é caro demais

| Campo | Conteúdo |
|---|---|
| Probabilidade | alta |
| Impacto | médio |
| Gatilho | tempo de computação inviável para `N ≥ 10^5` com `\|S\|` grande |
| Plano B | Bitsets para grafos médios; amostragem de fontes com IC; usar a versão universal (super-fonte) como feature barata; declarar aproximação |
| Dono | aluno |

### R4 — Deleção/janela deslizante é difícil

| Campo | Conteúdo |
|---|---|
| Probabilidade | alta |
| Impacto | médio |
| Gatilho | o incremental com expiração não bate a recomputação por época em tempo |
| Plano B | Recomputação periódica por épocas; rollback/segment tree como pesquisa; declarar a limitação e medir o custo |
| Dono | aluno |

Deleção **não é requisito** do núcleo. O memo define cortes por janela; a
manutenção incremental com expiração é extensão.

### R5 — Nenhum ganho em dados reais

| Campo | Conteúdo |
|---|---|
| Probabilidade | média |
| Impacto | alto (só na extensão) |
| Gatilho | E3 sem ganho na strata de pontes, ou regressão global |
| Plano B | Publicar teoria + synthetic + estudo de caso; analisar a negativa (por que a estrutura não ajuda? dados? ruído? tarefa?) |
| Dono | ambos |

Um resultado negativo bem analisado é publicável. O que não é aceitável é
esconder o resultado ou trocar a métrica depois de ver o número.

### R6 — PINT não reproduz

| Campo | Conteúdo |
|---|---|
| Probabilidade | média |
| Impacto | médio (só na extensão) |
| Gatilho | a reimplementação não chega perto dos números do artigo em synthetic |
| Plano B | Contatar autores/código oficial; simplificar para MP-TGN + features; declarar a limitação; usar TGN/TGAT como baselines principais |
| Dono | aluno |

### R7 — Hardware insuficiente

| Campo | Conteúdo |
|---|---|
| Probabilidade | alta |
| Impacto | médio |
| Gatilho | treinos em CPU passam de horas; datasets não cabem em 15,4 GB |
| Plano B | CPU para desenvolvimento; GPU em nuvem (Colab/Kaggle) para campanhas; subamostrar Reddit/LastFM; modelos menores |
| Dono | aluno |

O núcleo (definições + oráculo + dominadores) é CPU-first e cabe no hardware
local. O risco atinge apenas a extensão neural.

### R8 — Vazamento temporal ou bug silencioso

| Campo | Conteúdo |
|---|---|
| Probabilidade | média |
| Impacto | alto |
| Gatilho | métricas boas demais; features com timestamp futuro; incremental diferente da recomputação |
| Plano B | Testes de split; oráculo independente; fuzz; revisão de código; auditoria de features |
| Dono | ambos |

### R9 — Escopo inflado

| Campo | Conteúdo |
|---|---|
| Probabilidade | alta |
| Impacto | alto |
| Gatilho | tentar block-cut tree, hipergrafos, tempo contínuo e SOTA ao mesmo tempo |
| Plano B | Cortar para o núcleo C1–C2 + verificação; block-cut tree como stretch; extensões como trabalho futuro |
| Dono | orientador |

### R10 — Atraso de escrita

| Campo | Conteúdo |
|---|---|
| Probabilidade | média |
| Impacto | alto |
| Gatilho | o memo não tem R1–R10 verificados quando a implementação começa; o relatório não tem seção de definições quando a verificação termina |
| Plano B | Escrita semanal; o memo é o primeiro texto, não o último; usar os resultados JSON como esqueleto das tabelas |
| Dono | ambos |

---

## 2. Gates e pivôs

| Gate | Critério | Se passar | Se falhar |
|---|---|---|---|
| G0 — Fundação | Definições escritas; literatura mapeada; oráculo em R1–R10 | Seguir para T1–T6 | Reduzir para memo + oráculo |
| G1 — Formalização | T1/T2 provados; T3/T4 com prova ou contraexemplo | Seguir para algoritmos | Pivotar para “família de definições” sem teorema forte |
| G2 — Algoritmos | Evento/transição corretos contra oráculo; ator exato em `N ≤ 10³` | Extensão opcional | Reportar aproximação e limitação |
| G3 — Extensão | Um contraexemplo reproduzível ou um experimento sintético | Fechar relatório com extensão | Cortar extensão; fechar núcleo |

**Regra de pivô:** um gate falho não é fracasso; é informação. O plano B precisa
estar escrito **antes** do gate, não improvisado depois.

---

## 3. Fases de execução

| Fase | Foco | Entregável |
|---|---|---|
| F0 | Leitura, ambiente, oráculo | `docs/definitions.md`; ambiente 3.11/3.12 |
| F1 | Definições, T1–T6, R1–R10 | Memo revisado; G0/G1 |
| F2 | Dominadores, cortes de evento/transição | Implementação + comparação com oráculo |
| F3 | Cortes de ator, `κ`, bitsets | G2 |
| F4 | Extensão: temporal-WL ou atenção | G3, se houver fôlego |
| F5 | Relatório e apresentação | Texto final + slides |

**Folga:** não há buffers de meses. A folga é de escopo: F4 pode ser cortada sem
comprometer o núcleo.

---

## 4. Orçamento de compute

| Recurso | Estimativa | Uso |
|---|---|---|
| CPU local | 6C/12T, 15,4 GB | Desenvolvimento, synthetic pequeno, testes |
| GPU em nuvem | 0–50 h (opcional) | Treinos pequenos da extensão |
| Armazenamento | 10–50 GB | Dados brutos, features, resultados |
| Tempo de geração synthetic | 1–10 h CPU | 10^3–10^4 grafos pequenos |
| Tempo de treino synthetic | 1–3 h CPU/GPU | Modelos pequenos, se houver extensão |
| Tempo de treino real | 0 h no núcleo | Só extensão, com GPU em nuvem |

Se a GPU em nuvem não estiver disponível, o plano mínimo é: synthetic completo +
um dataset real subamostrado + estudo de caso. O núcleo não depende disso.

---

## 5. Cadência de trabalho

- **Semanal:** reunião com orientador (30–60 min); atualizar issues; rodar
  `pytest`; revisar o plano da semana.
- **Quinzenal:** leitura de artigo + fichamento em `06`.
- **Por fase:** revisão de riscos (este documento); checar se algum gate está em
  risco; atualizar `00_plano_geral.md`.
- **Ao fechar o núcleo:** auditoria de reprodutibilidade e revisão do relatório.

---

## 6. Rastreamento

- GitHub Projects com colunas `backlog`, `this phase`, `doing`, `review`,
  `done`.
- Labels: `theory`, `algorithm`, `implementation`, `experiment`, `writing`,
  `risk`.
- Milestones: `G0`–`G3`.
- Toda issue tem critério de aceite e link para o plano correspondente.
- Nenhuma issue “pesquisa” sem pergunta falsificável.

---

## 7. Definição de pronto (por entrega)

Uma entrega só conta como pronta se:

1. O código/teste/prova está no repositório.
2. O critério de aceite do plano foi verificado.
3. O resultado tem config, seed e comando reproduzível.
4. A limitação está escrita.
5. O plano correspondente foi atualizado.

Para o relatório, “pronto” inclui: pacote de reprodutibilidade e uma pessoa
externa consegue rodar o exemplo principal.

---

## 8. Plano de contingência

Se o projeto estiver atrasado ao fim de F2:

1. **Cortar** a extensão (F4) e o block-cut tree temporal (stretch).
2. **Reduzir** a verificação a R1–R10 + 50 grafos aleatórios.
3. **Manter** teoria + oráculo + dominadores + relatório.
4. **Declarar** as extensões como trabalho futuro, com plano concreto.
5. **Não** cortar a definição, a redução ao estático ou a avaliação honesta.

O que **não** se corta: a definição, a redução ao estático, o contraexemplo e a
avaliação honesta. São o núcleo da contribuição.

---

## 9. Sinais de alerta precoce

- Nenhum commit de código depois de F0.
- O memo não tem R1–R10 quando a implementação começa.
- O oráculo não concorda com os rótulos do memo em F1.
- O WL separa todos os pares em F4 (R2).
- Nenhum resultado synthetic ao fim de F4.
- Nenhuma seção do relatório escrita quando a verificação termina.

Cada sinal tem uma ação no registro de riscos; não esperar o gate para agir.
