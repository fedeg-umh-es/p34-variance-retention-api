# Runbook

1. Colocar un CSV crudo en `data/raw/<dataset>.csv` con columnas `date`, `y`.
2. Crear entorno e instalar dependencias.
3. Ejecutar `python scripts/run_p34_pipeline.py --dataset <dataset>`.
4. Revisar:
   - `outputs/predictions/`
   - `outputs/metrics/`
   - `outputs/tables/variance_retention_summary.csv`
   - `outputs/reports/run_summary.csv`
