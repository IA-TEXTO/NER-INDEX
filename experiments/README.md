# Arquivo de experimentos

Os datasets versionados ficam em `experiments/datasets/`. Cada execução deve
ser arquivada em uma pasta própria com a data da execução:

```text
experiments/
├── datasets/
└── runs/
    └── AAAA-MM-DD/
        ├── benchmark.json
        ├── summary.csv
        ├── weight_sweep.json
        └── metadata.json
```

Para criar as pastas de uma nova execução:

```bash
python3 scripts/create_experiment_run.py
python3 scripts/create_experiment_run.py --date 2026-09-21
```

Os resultados de 21/09/2026 estão em `experiments/runs/2026-09-21/`.
