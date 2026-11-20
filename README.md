# Biconectividade temporal em TGNs

Projeto de mestrado sobre gargalos temporais em Temporal Graph Networks. O
objetivo do núcleo é definir cortes de ator, evento e transição em streams de
eventos, provar o que se reduz ao caso estático e verificar os rótulos por
código antes de qualquer arquitetura neural.

Os planos estão em `plans/` e o memo formal em `docs/definitions.md`.

## Estado

O memo de definições está na versão 0.1. O oráculo de força bruta, os dominadores
no DAG de expansão $D_{ev}^s$ e os cortes de ator estão implementados. A suíte
tem 122 testes (R1–R10, testes diferenciais, redução estática T1 e casos-limite)
e as checagens aleatórias ficam em `results/metrics/random_checks.json`. Nada de
rede neural foi implementado ainda.

## Estrutura

```
tgbiconn/       biblioteca (stream, alcançabilidade, DAG de eventos, oráculo)
tests/          testes e exemplos do memo
scripts/        verificação e geração de resultados
results/        métricas em JSON
```

## Como rodar

```
.\venv\Scripts\python.exe -m pip install -e ".[dev]"
.\venv\Scripts\python.exe -m pytest -q
.\venv\Scripts\python.exe scripts\01_verify_examples.py
.\venv\Scripts\python.exe scripts\02_random_checks.py
.\venv\Scripts\python.exe scripts\03_scale_benchmark.py
.\venv\Scripts\python.exe scripts\04_approximation_error.py
```

## Decisões recentes

- **D14:** o núcleo roda em Python 3.14 usando só a stdlib. O ambiente 3.11/3.12
  com PyTorch fica para quando a extensão neural começar.
- **D15:** "corte trivial" é um atributo do par testemunha (fonte com um único
  evento de partida ou alvo com um único evento de chegada), não do evento
  isolado. O conjunto de cortes não muda; o rótulo é reportado à parte.
- **D16:** o oráculo devolve o conjunto global de cortes (com uma testemunha por
  corte) e uma consulta por par. Os exemplos do memo usam as duas leituras.
