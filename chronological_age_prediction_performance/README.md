# Chronological-age prediction performance

## Export MetaClock-chronological weights

The fitted weights are in `model_weights/`.

```bash
python -m chronological_age_prediction_performance.export_metaclock_weights
```

## Compare model architectures and component clocks

```bash
python -m chronological_age_prediction_performance.train_test_architectures
```

The regularized linear models fit preprocessing within each training fold and
refit the selected pipeline on the training data. All architectures, including
the neural network, are evaluated on held-out datasets.

## Cumulative component-clock ablation

```bash
python -m chronological_age_prediction_performance.train_test_ablation
```
