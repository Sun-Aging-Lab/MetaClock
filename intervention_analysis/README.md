# Intervention and exposure analyses

## Run the analysis

```bash
python -m intervention_analysis.run_biometaclock_intervention_analysis
```

To use a separate results table, run
`python -m intervention_analysis.plot_geo_biometaclock_volcano_fdr --help`
for the cohort and external-study options.

## Re-score the external model

```bash
python -m intervention_analysis.run_biometaclock_intervention_analysis \
  --run-dir path/to/your/metaclock19_prediction_run \
  --output-dir results/figure5_rescored
```

## External intervention UMAP

```bash
uv sync --frozen --group intervention-umap
uv run --frozen --group intervention-umap python -m intervention_analysis.external_umap \
  --run-dir path/to/your/metaclock19_prediction_run \
  --output-dir results/intervention/external_umap
```
