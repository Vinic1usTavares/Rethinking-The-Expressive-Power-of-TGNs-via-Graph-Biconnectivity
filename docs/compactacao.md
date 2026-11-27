# Compactação da sessão — "Próximos passos a partir de plans/"

Projeto: `Rethinking-The-Expressive-Power-of-TGNs-via-Graph-Biconnectivity` (mestrado, deep learning)
Sessão opencode `ses_e0a51e64cffeTY4rUBtcqO5ctF` · 601 mensagens · 9 compactações automáticas · gerada até 27/11/2026
Por que parou: cota gratuita esgotada (deepseek free-limit e depois gemini free tier, 250k tokens/min). As 4 tentativas de compactação manual falharam pelo mesmo motivo.

## Objetivo
- Implementar o núcleo do mestrado sobre biconectividade temporal em TGNs e a extensão neural, seguindo `plans/`.
- Fase atual: deep learning no regime de **teste justo (B)**, com E1 primeiro.

## Regras do usuário (valem para o resto da sessão)
- Teste justo (B): o modelo recebe stream/features causais, nunca rótulos do oráculo (`is_cut`, `criticality`, `dominance`, `κ` não entram como entrada; só como teto/análise).
- **Não fazer `git push`** nesta fase. Commits locais são permitidos.
- Evitar aparência de código gerado por IA: comentários curtos, sem docstrings excessivas.
- Python 3.12 para a extensão neural (`venv312`, torch 2.15.0+cpu); núcleo em Python 3.14/stdlib (`venv`). Não instalar PyTorch no `venv`.
- PyTorch puro, sem PyG; TGN/TGAT com `index_add_`.
- Ordem aprovada: ambiente/smoke → gerador S1/S2/S4/S5 → arrays+máscaras+split causal → baseline overfit 10 grafos → T-Hourglass × T-Cycle vs temporal-WL → E1/E2 com TGN/TGAT → dados reais/E3 por último.
- Decisão mais recente do usuário: **adicionar E1-global** (manter E1-pair e acrescentar tarefa global com `oracle.actor_cuts`/`event_cuts`, usando S9 = Figura S4 como teste de expressividade).

## Concluído
- Núcleo: `temporal_graph`, `expansion`, `reachability`, `oracle`, `examples`, `dominators`, `biconnectivity`, `incremental`, `features` (R1–R10, dominadores, cortes de ator/evento/transição, incremental, visualização HTML, κ por fluxo). P3 e P4 fechados.
- Neural: `tgbiconn/synthetic.py` (S1/S2/S4/S5, rótulos relativos ao par via `oracle.pair_cuts`), `dl/features.py` (com `snapshot(t_max)` livre de vazamento), `dl/data.py` (split estratificado, `check_no_overlap`), `dl/models.py` (`ActorEventMLP`), `dl/metrics.py`, `dl/train.py`, `dl/temporal_wl.py`.
- Scripts: `09_dl_smoke` (ok), `10_overfit_baseline` (10 grafos, exact 1.000), `11_wl_search`, `12_wl_counterexample`; `00_check_all.py` termina com "tudo passou". Suíte: 352 testes passando no `venv312`.
- Contraexemplo da Figura S4 (Souza et al., 2022; dois triângulos temporais disjuntos × ciclo de 6): `dl/counterexample.py`, `tests/test_counterexample.py`, `results/metrics/wl_counterexample.json`.
- Planos atualizados: `plans/01`, `04` (§1.7 piloto), `07` (status do risco R2).

## Descobertas
1. **WL × S1/S2:** a comparação 1:1 T-Hourglass × T-Cycle não valia: as famílias sempre diferem em `n` e `m`, então os "0 colisões" iniciais eram só diferença de tamanho. Corrigido e documentado.
2. **WL com empates de timestamp:** em 2.700 grafos há 1 ambígua, resolvida só pelo desempate de `eid`. Com timestamps distintos (4.305 grafos) e com `include_eid=True`: 0 ambíguas. Conclusão no JSON: `positivo_por_desempate`.
3. **Figura S4:** o WL não-dirigido colide em todas as rodadas e as cores dos nós correspondentes são iguais, mas os rótulos globais diferem (0 atores de corte nos triângulos × 6 no ciclo). É contraexemplo válido **só para a tarefa global (existencial)**. Para a tarefa relativa ao par (s,w), o WL condicionado por fonte/alvo separa os grafos (o par (u1,v1) é alcançável num e não no outro), então a Figura S4 não serve para o E1-pair atual.

## Estado do repositório
- Último commit: `dd86594` "adiciona contraexemplo WL e corrige comparacao S1xS2" (commits anteriores: `8ae1b5e`, `508ab3f`, `151551b`). Nada enviado ao `origin`.
- **Alterações não commitadas e sem teste rodado** (feitas logo depois da decisão E1-global):
  - `tgbiconn/synthetic.py`: campo `global_labels` em `SyntheticGraph`; `_build` calcula `global_labels` via `oracle.actor_cuts`/`event_cuts`; constantes `COUNTEREXAMPLE_*`; `t_counterexample` (família S9); `generate` aceita `"S9"`.
  - `dl/counterexample.py`: import trocado para usar as constantes de `synthetic`.
  - `dl/features.py`: `event_features` e `actor_features` passam a aceitar `source`/`target` opcionais (modo global, sem consulta). O corpo de `actor_features` foi só parcialmente reescrito; revisar.
  - `git status` e a suíte completa precisam ser rodados antes de qualquer commit.

## Próximos passos
1. `git status`; rodar `.\venv312\Scripts\python.exe -m pytest -q` e `.\venv\Scripts\python.exe scripts\00_check_all.py`; corrigir o que quebrou nas edições acima (conferir sobretudo `dl/features.py` e se os testes de `synthetic` ainda passam com o novo campo).
2. Fechar S9/E1-global: testes para `t_counterexample` e `global_labels`; incluir S9 em `dl/data.py` (`build_sample` com rótulos globais); registrar em `plans/04`.
3. Rodar o baseline no modo global e checar que S9 separa o que o WL não separa.
4. Só então TGN/TGAT em PyTorch puro: E1-pair e E1-global, depois E2; dados reais/E3 por último.
5. Commit local (sem push).

## Arquivos-chave
`tgbiconn/synthetic.py`, `tgbiconn/oracle.py`, `dl/features.py`, `dl/data.py`, `dl/temporal_wl.py`, `dl/counterexample.py`, `scripts/10_overfit_baseline.py`, `scripts/11_wl_search.py`, `scripts/12_wl_counterexample.py`, `results/metrics/{wl_search,wl_counterexample,dl_overfit}.json`, `plans/01`, `03`, `04`, `07`, `references/2209.15059v1.pdf` (Figura S4, p. 24).

## Contexto útil
- Comandos (PowerShell): núcleo `.\venv\Scripts\python.exe`; DL `.\venv312\Scripts\python.exe`; usar `$env:PYTHONIOENCODING='utf-8'`.
- Testes DL usam `pytest.importorskip("numpy")` e são pulados no `venv` 3.14.
- `EventStream` ordena por `(t, eid)`; o oráculo usa esse desempate.
- Cada aresta não-dirigida de S9 vira dois eventos dirigidos no mesmo instante.
- Uso da sessão: ~2,25M tokens de entrada, ~210k de saída, custo ≈ US$ 0,67.
