Direct models select CpGs from methylation data. Meta models use component-clock
predictions. Preprocessing and model selection use only training data, and each
selected model is evaluated on held-out samples.

## Array generalization

```bash
python -m generalization.array.download_geo
python -m generalization.array.predict_components
python -m generalization.array.prepare_training_inputs
sbatch generalization/array/submit_array_generalization.sbatch
python -m generalization.array.plot_array_generalization
```

### Single array dataset

```bash
python -m generalization.array.download_geo --gse GSE184221
python -m generalization.array.predict_components --gse GSE184221
python -m generalization.array.prepare_training_inputs --gse GSE184221
sbatch generalization/array/GSE184221_methylchip40.sbatch
```

## Tissue generalization

```bash
python -m generalization.tissue.download_geo
python -m generalization.tissue.predict_components
python -m generalization.tissue.prepare_training_inputs
sbatch generalization/tissue/submit_tissue_generalization.sbatch
python -m generalization.tissue.plot_tissue_generalization
```

The one-dataset Slurm files are `GSE175458_lung.sbatch`,
`GSE232891_saliva.sbatch`, and `GSE287331_breast.sbatch`. The three preparation
commands accept the matching repeatable `--gse` option.

## Species

```bash
python -m generalization.species.fetch_gse223748
python -m generalization.species.prepare_species_gse223748_inputs
sbatch generalization/species/submit_species_elasticnetcv_components.sbatch
sbatch generalization/species/submit_species_loo_features.sbatch
sbatch generalization/species/submit_species_generalization.sbatch
python -m generalization.species.plot_species_generalization
python -m generalization.species.plot_species_evolution
```

Wait for all component fits to finish before building the leave-one-species-out
features, then run species training before either plotting command.
