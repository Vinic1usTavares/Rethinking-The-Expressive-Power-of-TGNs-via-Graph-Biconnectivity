# Resultados

Os arquivos versionados aqui são determinísticos: nenhum guarda tempo de
execução. O benchmark de escala fica em `results/raw/` porque o tempo depende da
máquina.

| Arquivo | Conteúdo | Comando |
|---|---|---|
| `metrics/examples_R1_R10.json` | rótulos dos 13 casos do memo, com testemunha, hash e comparação com o esperado | `scripts/01_verify_examples.py` |
| `metrics/random_checks.json` | 100 streams aleatórios contra o oráculo e 100 grafos estáticos contra `networkx` | `scripts/02_random_checks.py` |
| `metrics/actor_approximation.json` | recall da aproximação conservadora de cortes de ator, por `Δ`, e tabela dos exemplos | `scripts/04_approximation_error.py` |

Tudo junto:

```
.\venv\Scripts\python.exe scripts\00_check_all.py
```

## O que cada checagem cobre

- **R1–R10:** conjunto global e conjunto do par destacado para cortes de ator,
  evento e transição; testemunhas; cortes triviais; `κ` em R1 e R3.
- **random_checks:** eventos e transições contra o oráculo; cortes de ator exatos
  contra o oráculo; aproximação conservadora como subconjunto; `idom` contra
  `networkx.immediate_dominators`; redução T1 contra
  `networkx.articulation_points`.
- **actor_approximation:** a conservadora nunca produz falso positivo; o número
  reportado é o recall (cortes exatos recuperados). Em 200 streams, ficou entre
  0,76 e 0,79. R1 é o único exemplo do memo em que ela perde um corte.

## O que ainda não está coberto

- Atualização incremental de dominadores sob inserção de eventos.
- Dominadores de grupo (T12) e a complexidade exata do corte de ator.
- Extensão neural (TGN/TGAT/PINT e Temporal GD-WL), que depende de PyTorch.

## Ambiente

Python 3.14.4 no `venv/`, com `pytest`, `hypothesis` e `networkx`. O núcleo usa
apenas a biblioteca padrão; `networkx` aparece só nas checagens diferenciais.
O benchmark de escala é de uma máquina Ryzen 5 5500U com 15,4 GB de RAM, sem
CUDA; os tempos não devem ser lidos como limite do algoritmo.
