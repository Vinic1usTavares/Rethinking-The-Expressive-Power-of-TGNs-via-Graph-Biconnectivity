# Biconectividade temporal em TGNs

Projeto de mestrado sobre gargalos temporais em Temporal Graph Networks. O
objetivo do núcleo é definir cortes de ator, evento e transição em streams de
eventos, provar o que se reduz ao caso estático e verificar os rótulos por
código antes de qualquer arquitetura neural.

Os planos estão em `plans/` e o memo formal em `docs/definitions.md`.

## Estado

O memo de definições está na versão 0.1. O oráculo de força bruta, os dominadores
no DAG de expansão $D_{ev}^s$, os cortes de ator, os dominadores incrementais e
as features temporais (distâncias, dominância, criticalidade e $\kappa$ por fluxo)
estão implementados. A suíte tem 409 testes (R1–R10, diferenciais, T1,
casos-limite, incremental, features e DL) e as checagens ficam em
`results/metrics/`.

A extensão neural tem um **MLP sobre features causais**, sem message passing.
TGN, TGAT e PINT ainda **não** foram implementados. O E1 foi rodado com 120
grafos × 5 seeds: 47,9% no E1-pair e 27,4% no E1-global (agregado sem S9); o S9
fica em 0,0% nos dois lados. As figuras de E1 são geradas a partir dos JSONs por
`scripts/18_e1_figures.py` (ver `plans/04_dados_e_experimentos.md`).

## Estrutura

```
tgbiconn/       stream, alcançabilidade, DAG/dominadores, oráculo e cortes
dl/             features causais, dados, MLP, WL temporal e contraexemplo
tests/          testes e exemplos do memo
scripts/        verificações, medições e runner único
results/        métricas em JSON (ver `results/README.md`)
```

## Como rodar (núcleo)

```
.\venv\Scripts\python.exe -m pip install -e ".[dev]"
.\venv\Scripts\python.exe scripts\00_check_all.py
```

O runner executa `pytest` e as verificações que geram os JSON versionados.
Para o benchmark incremental (grava em `results/raw/`):

```
.\venv\Scripts\python.exe scripts\06_incremental_benchmark.py
```

## Ambiente neural (Python 3.12)

O núcleo continua só com a stdlib. A extensão neural usa um ambiente separado,
`venv312/`, que é ignorado pelo Git:

```
py -3.12 -m venv venv312
.\venv312\Scripts\python.exe -m pip install -U pip
.\venv312\Scripts\python.exe -m pip install -e ".[dev,dl]"
.\venv312\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\venv312\Scripts\python.exe scripts\00_check_env.py
.\venv312\Scripts\python.exe -m pytest -q
```

O extra `dl` instala `numpy` e `matplotlib`; o `torch` é instalado à parte para
garantir a roda CPU.

Para rodar as verificações separadamente:

```
.\venv\Scripts\python.exe scripts\01_verify_examples.py
.\venv\Scripts\python.exe scripts\02_random_checks.py
.\venv\Scripts\python.exe scripts\04_approximation_error.py
.\venv\Scripts\python.exe scripts\05_incremental_check.py
.\venv\Scripts\python.exe scripts\08_features_check.py
```

Os benchmarks `03` (escala) e `06` (incremental) gravam tempos em `results/raw/`.

## Ver os exemplos

Para abrir os casos R1–R10 no navegador, com o DAG de expansão e remoção
interativa:

```
.\venv\Scripts\python.exe scripts\07_examples_view.py
```

O script gera `docs/examples.html` (autocontido e fora do Git).

## Decisões recentes

- **D14:** o núcleo roda em Python 3.14 usando só a stdlib. O ambiente 3.11/3.12
  com PyTorch fica para quando a extensão neural começar.
- **D15:** "corte trivial" é um atributo do par testemunha (fonte com um único
  evento de partida ou alvo com um único evento de chegada), não do evento
  isolado. O conjunto de cortes não muda; o rótulo é reportado à parte.
- **D16:** o oráculo devolve o conjunto global de cortes (com uma testemunha por
  corte) e uma consulta por par. Os exemplos do memo usam as duas leituras.
