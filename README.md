# MetaClock workflow

![MetaClock workflow diagram](diagram.png)

## Project overview

MetaClock is an integrated framework that combines
predictions from multiple established epigenetic clocks into meta
models. This repository organizes the reproducible downstream workflows used
to evaluate chronological-age prediction, quantify generalization across array
platforms, tissues, and species, and study biological-age associations with
disease and interventions.

## Environment

Install [uv](https://docs.astral.sh/uv/) and create the locked Python 3.11
environment from the repository root:

```bash
uv sync --frozen
```

## MetaClock Python package

### Install from PyPI

```bash
python -m pip install aging_metaclock
```

### Local development

```bash
python -m pip install -e .
```

### Fit and predict

Pass a pyaging-compatible AnnData object or `.h5ad` file and an ordered list
of component-model names.

```
import metaclock

component_model_list = [
    "horvath2013",
    "hannum",
    "dnamphenoage",
]

model = metaclock.fit(
    train_adata,
    component_model_list,
    "elastic_net",
)

predicted_age = model.predict(test_adata)
```

Set `pyaging_dir` to use an existing local weight cache.

### Standalone component predictions

```python
component_outputs = metaclock.predict_components(
    test_adata,
    component_model_list,
)
```
