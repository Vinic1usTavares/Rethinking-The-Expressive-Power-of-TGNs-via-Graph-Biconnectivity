# 05 — Escrita, relatório e publicações

**Objetivo:** transformar o núcleo do projeto em um relatório curto e auditável,
com uma narrativa única, e deixar claro o que seria um artigo — sem confundir a
entrega da disciplina com um programa de mestrado.

**Status:** proposta inicial. O memo `docs/definitions.md` existe; nenhum
relatório foi escrito; nenhum artigo foi submetido.

---

## 0. Narrativa do relatório

O relatório conta uma história em três atos, com um quarto ato opcional:

1. **O problema:** biconectividade é uma noção estabelecida no caso estático,
   mas não há generalização temporal que se reduza ao estático e respeite a
   assimetria da alcançabilidade.
2. **A fundação:** definimos cortes de ator, evento e transição; provamos a
   redução ao estático no nível de ator; mostramos que o nível de evento é o
   análogo de aresta, não de vértice. A estrutura central é o **dominador de
   grupo**, não o dominador de nó.
3. **A verificação:** implementamos um oráculo de remoção e uma versão por
   dominadores; os dois concordam nos exemplos R1–R10 e em grafos aleatórios
   pequenos. O que não foi verificado fica explicitamente marcado.
4. **Extensão (opcional):** contraexemplo para temporal-WL, Temporal
   GD-Attention ou estudo de caso. Só entra se o núcleo estiver fechado.

O fio condutor é: **“o que é um gargalo temporal e o que é preciso ver para
detectá-lo?”** A resposta não é “mais uma camada”; é uma estrutura
(dominadores de grupo) e uma forma de calculá-la.

---

## 1. Estrutura do relatório final

| Seção | Conteúdo | Páginas-alvo |
|---|---|---|
| 1. Introdução | Motivação, pergunta, contribuições, o que ficou fora | 2–3 |
| 2. Fundamentação | TGNs, temporal-WL, dominadores, biconectividade estática | 3–4 |
| 3. Definições | A1–A4, B1–B2, `D_ev`, T1–T6, R1–R10 | 6–8 |
| 4. Algoritmos | Oráculo, dominadores, cortes de evento/transição, complexidade | 4–5 |
| 5. Verificação | R1–R10, grafos aleatórios, concordância entre algoritmos | 3–4 |
| 6. Extensão | Um resultado de temporal-WL ou de atenção, se houver | 2–4 |
| 7. Limitações e trabalhos futuros | Block-cut tree, 2-conectividade, deleção, ruído | 1–2 |
| 8. Conclusão | O que foi provado, medido e conjecturado | 1 |

**Regra:** cada seção de resultado tem um parágrafo “o que é novo em relação ao
estado da arte” e uma tabela “provado / medido / conjecturado”. O relatório não
pode depender de um artigo futuro.

**Regra de honestidade:** o que não foi implementado ou verificado não é
apresentado como resultado. “Não definido” é uma resposta legítima e está no §9
de `docs/definitions.md`.

---

## 2. Artigo (opcional)

Se o núcleo estiver fechado e houver fôlego, o material dá **um** artigo, não
três.

**Título provisório:** *Temporal Biconnectivity: Group Cuts and the Limits of
Temporal WL*.

**Conteúdo mínimo:**

- Definições A1–A4/B1–B2; T1 (redução), T2, T6 (grupo).
- Um contraexemplo verificado por código para temporal-WL.
- Pelo menos uma família sintética com gap claro.

**Formato:** workshop de grafos temporais ou nota técnica; conferência principal
só se o contraexemplo e a verificação estiverem sólidos.

**Critério para retomar o artigo:** T1, T2 e T6 provados; R1–R10 verificados;
contraexemplo reproduzível; nenhuma promessa de arquitetura não implementada.

**O que não fazer:** prometer Temporal GD-Attention, benchmarks reais e
block-cut tree no mesmo texto. São três artigos diferentes, e nenhum é
necessário para a disciplina.

---

## 3. Ordem de escrita

| Ordem | Entrega | Critério |
|---|---|---|
| 1 | Seção de definições | A1–A4/B1–B2 com exemplos e não-exemplos |
| 2 | Seção de algoritmos | Oráculo e dominadores descritos o suficiente para reproduzir |
| 3 | Seção de verificação | Tabela R1–R10 + teste aleatório + comando |
| 4 | Introdução e conclusão | Promessas alinhadas ao que foi entregue |
| 5 | Limitações | Lista explícita, sem eufemismo |
| 6 | Extensão | Só se as anteriores estiverem fechadas |

**Cadência:** escrever a definição antes do algoritmo, o algoritmo antes do
resultado, o resultado antes da introdução. A introdução é o último texto a ser
fechado, porque é onde a tentação de prometer demais é maior.

---

## 4. Revisão interna (substitui a qualificação)

Não há banca de qualificação. Há duas revisões:

1. **Revisão do orientador** sobre `docs/definitions.md`: definições, provas,
   exemplos e escopo. Critério: nenhum teorema “sse” sem prova; nenhum exemplo
   sem testemunha.
2. **Revisão técnica** do oráculo e dos rótulos: rodar R1–R10, conferir JSON,
   verificar que a versão por dominadores concorda com o oráculo.

O ponto central é convencer que a definição é sólida e que a verificação é
reproduzível, não que os experimentos estão prontos.

---

## 5. Padrões de escrita e artefatos

- **Markdown** no repositório para o relatório e o memo; LaTeX apenas se houver
  exigência de formatação.
- **Figuras geradas por scripts**, nunca editadas à mão.
- **Tabela “esperado vs. obtido”** em toda verificação; explicita o que é
  reprodução e o que é novo.
- **Limitações** em seção própria, não escondidas no apêndice.
- **Código e dados** com comando único de reprodução; DOI só se houver artigo.
- **Checklist de reprodutibilidade:** seeds, configs, versões, tempo, hardware.
- **Nenhum número digitado à mão:** todo número vem de `results/metrics/`.

---

## 6. Métricas de sucesso

| Dimensão | Meta |
|---|---|
| Definições | A1–A4/B1–B2 com quantificadores explícitos |
| Teoria | T1, T2, T5, T6 com prova; T3/T4 com prova ou contraexemplo |
| Verificação | R1–R10 + 100 grafos aleatórios; oráculo e dominadores concordam |
| Código | Biblioteca mínima com testes e um comando de reprodução |
| Relatório | 15–25 páginas, com limitações explícitas |
| Artigo | Opcional; um, não três |

---

## 7. Riscos de escrita

| ID | Risco | Mitigação |
|---|---|---|
| W1 | O relatório promete arquitetura que não foi implementada | Congelar o escopo no que foi verificado; extensão em seção separada |
| W2 | Definições e código divergem | R1–R10 como contrato; relatório cita o JSON |
| W3 | Texto longo e sem foco | Três atos; cada seção responde a uma pergunta |
| W4 | Números inconsistentes entre texto e resultados | Pipeline único; tabela “esperado vs. obtido” |
| W5 | Tempo gasto em artigo antes do núcleo | Artigo é o último item da fila, não o primeiro |
| W6 | Limitações viram desculpa | Lista curta e específica, com o que foi tentado |
