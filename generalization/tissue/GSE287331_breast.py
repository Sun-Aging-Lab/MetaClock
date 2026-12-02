#!/usr/bin/env python3
from generalization.group_cli import training_main
from generalization.tissue.datasets import DATASETS, DEFAULT_RESULTS

if __name__ == "__main__":
    raise SystemExit(
        training_main(
            DATASETS,
            DEFAULT_RESULTS,
            "Train/test GSE287331 breast",
            fixed_dataset="GSE287331",
        )
    )
