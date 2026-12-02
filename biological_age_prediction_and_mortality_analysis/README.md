# Biological-age prediction and mortality analysis

## Plot the bundled results

```bash
python -m biological_age_prediction_and_mortality_analysis.plot_figure4
```

## Prepare the shared InCHIANTI dataset

```bash
python -m biological_age_prediction_and_mortality_analysis.prepare_inchianti_dataset \
  --dnam-rdata path/to/your/methylation.RData \
  --lab-sas path/to/your/baseline_labs.sas7bdat
```

You can also set `DNAM_RDATA_PATH` and `LAB_SAS_PATH` in the preparation script.

## 1. Biological-age prediction

Run this step after preparing the shared InCHIANTI dataset.

```bash
python -m biological_age_prediction_and_mortality_analysis.run_biological_age_prediction
```

## 2. Duplicate-sample reliability

Run biological-age prediction first to generate the held-out predictions.

```bash
python -m biological_age_prediction_and_mortality_analysis.run_duplicate_sample_reliability
```

## 3. External disease analysis

Set `DATASET_PATH` in `run_external_disease_analysis.py` to your external
methylation dataset. If you need the fitted baseline model, run biological-age
prediction first.

```python
DATASET_PATH = Path("path/to/your/file")
```

```bash
python -m biological_age_prediction_and_mortality_analysis.run_external_disease_analysis
```

## 4. Mortality in FHS and WHI

```bash
python -m biological_age_prediction_and_mortality_analysis.run_cox_analysis
python -m biological_age_prediction_and_mortality_analysis.run_kaplan_meier_analysis
```

### Local participant follow-up and clock scores

```bash
python -m biological_age_prediction_and_mortality_analysis.run_kaplan_meier_analysis \
  --private-cohort-dir path/to/your/mortality_data
```

To use existing survival curves, pass `--private-curve-dir path/to/your/curve_tables`.

## CpG-weight enrichment

The [GO BP workflow](enrichment/README.md) covers component-model fitting,
CpG ranking and region-level enrichment.
