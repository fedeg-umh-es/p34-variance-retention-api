# P34

Libreria y pipeline reproducible, minima y orientada a paper para soportar la evidencia computacional de P33 sobre variance retention, ghost skill y diagnostic skill adjustment en forecasting multi-horizonte de PM10 bajo rolling-origin.

## Alcance

P34 permite:

- cargar datasets diarios con contrato minimo `date`, `y`
- definir splits rolling-origin sin leakage
- correr persistence, seasonal persistence, un modelo lineal autoregresivo y un boosting tabular con lags
- guardar predicciones normalizadas
- calcular metricas y skill relativa a baseline
- construir `outputs/tables/variance_retention_summary.csv`

## Estructura

- `scripts/`: entradas CLI del pipeline
- `src/`: libreria modular
- `tests/`: pruebas unitarias del nucleo metodologico
- `docs/`: protocolo, diccionario de datos y runbook

## Uso rapido

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python scripts/run_p34_pipeline.py --dataset sample_pm10
```

## Contratos de datos

### Dataset procesado

- `date`
- `y`

### Predicciones

- `dataset`
- `model`
- `fold`
- `origin_date`
- `horizon`
- `date`
- `y_true`
- `y_pred`

### Skill agregada

- `dataset`
- `model`
- `horizon`
- `skill`

### Tabla final diagnostica

- `dataset`
- `model`
- `horizon`
- `skill`
- `alpha`
- `skill_vp`
- `collapse_flag`
- `inflation_flag`
- `near_ideal_flag`
