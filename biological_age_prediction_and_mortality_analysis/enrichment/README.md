# CpG-weight GO enrichment

## Reproduce the GO BP results

Supply the UCSC hg18-to-hg19 chain for the 27K probes.

```bash
Rscript biological_age_prediction_and_mortality_analysis/enrichment/build_27k_450k_epic_union_background.R results/enrichment/array_union path/to/your/file
python -m biological_age_prediction_and_mortality_analysis.enrichment.select_top_bottom_cpg_foregrounds
for model in chrono bio; do
  Rscript biological_age_prediction_and_mortality_analysis/enrichment/run_rgreat_top_bottom_enrichment.R "$model" go_bp
done
python -m biological_age_prediction_and_mortality_analysis.enrichment.plot_top_bottom_enrichment
```

## Rebuild the CpG weights

### Use the bundled fitted meta weights

```bash
go=biological_age_prediction_and_mortality_analysis.enrichment
union=results/enrichment/array_union/platform_membership.csv.gz
python -m "$go.rebuild_cpg_weights" chrono --component-weights path/to/chrono_coefficients.csv --membership "$union" --output-dir results/enrichment/weights/chrono
python -m "$go.rebuild_cpg_weights" bio --component-weights path/to/bio_coefficients.csv.gz --membership "$union" --output-dir results/enrichment/weights/bio
python -m "$go.select_top_bottom_cpg_foregrounds" --selected-cpgs results/enrichment/weights/chrono/selected_cpg_weights.csv results/enrichment/weights/bio/selected_cpg_weights.csv
```

### Refit from component predictions

The biological-age refit also requires the prepared InCHIANTI cohort.

```bash
python -m "$go.rebuild_cpg_weights" chrono --component-weights path/to/chrono_coefficients.csv --membership "$union" --output-dir results/enrichment/refit/chrono --predictions chronological_age_prediction_performance/training_component_clock_predictions.csv
python -m "$go.rebuild_cpg_weights" bio --component-weights path/to/bio_coefficients.csv.gz --membership "$union" --output-dir results/enrichment/refit/bio --predictions biological_age_prediction_and_mortality_analysis/outputs/biological_age_prediction/component_clock_predictions.csv --matched-samples biological_age_prediction_and_mortality_analysis/outputs/preprocessing/inchianti_analysis_ready.parquet
```

## Other gene-set libraries

For KEGG, Reactome or Hallmark, pass the directory containing the corresponding
GMT file as the fifth argument. After running all four libraries, use
`--library all` with the plotting command.

```bash
for library in kegg_2021_human reactome_pathways_2024 msigdb_hallmark_2020; do
  for model in chrono bio; do
    Rscript biological_age_prediction_and_mortality_analysis/enrichment/run_rgreat_top_bottom_enrichment.R "$model" "$library" results/enrichment/inputs results/enrichment/array_union/background_27k_450k_epic_union_hg19.bed.gz path/to/your/directory
  done
done
```
