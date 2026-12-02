#!/usr/bin/env python3
"""Rebuild the Figure 4 external-disease panel from public group summaries."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from statsmodels.stats.multitest import multipletests

from .plotting import configure_style, save_vector_pair

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / "external_disease_summary"
INPUTS = (
    INPUT_DIR / "external_disease_metaclock19_sexfix_three_model_summary.csv",
    INPUT_DIR / "external_disease_remaining9_three_model_summary.csv",
)
OUTPUT_DIR = ROOT / "outputs" / "figure4_external_disease"
STEM = "03_external_disease_heatmap"
MODELS = ("metaclock19", "baseline", "dnamphenoage")
MODEL_LABELS = ("MetaClock\n-physiological", "Baseline", "DNAm PhenoAge")
PUBLIC_COLUMNS = (
    "accession", "disease", "control_n", "disease_n", "model",
    "mean_difference_disease_minus_control", "welch_ttest_p_value",
)
COHORTS = (
    ("GSE87648", "Bowel", "IBD"),
    ("GSE42861", "rheumatoid_arthritis", "RA"),
    ("GSE149318", "obesity", "OB"),
    ("GSE281691", "carcinoma", "HCC"),
    ("GSE53740", "neurodegenerative_tauopathy", "NDT"),
    ("GSE220622", "atherosclerosis", "ATH"),
    ("GSE96879", "lupus", "SLE"),
)


def star(p_value: float) -> str:
    return "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""


def build_source(paths: tuple[Path, ...] = INPUTS) -> pd.DataFrame:
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        if missing := set(PUBLIC_COLUMNS).difference(frame.columns):
            raise KeyError(f"{path} is missing columns: {sorted(missing)}")
        frames.append(frame.loc[frame["model"].isin(MODELS), list(PUBLIC_COLUMNS)])
    cohorts = pd.DataFrame(COHORTS, columns=["accession", "disease", "disease_label"])
    cohorts["disease_order"] = cohorts.index
    source = pd.concat(frames, ignore_index=True).merge(
        cohorts, on=["accession", "disease"], how="inner", validate="many_to_one"
    )
    if source.duplicated(["accession", "model"]).any() or len(source) != len(COHORTS) * len(MODELS):
        raise ValueError("Expected one result for each of the seven cohorts and three models.")
    if not np.isfinite(source["mean_difference_disease_minus_control"]).all():
        raise ValueError("Age-residualized score differences must be finite.")
    if not source["welch_ttest_p_value"].between(0, 1, inclusive="both").all():
        raise ValueError("Raw p-values must be between zero and one.")
    source["bh_q_value"] = source.groupby("model")["welch_ttest_p_value"].transform(
        lambda p: multipletests(p, method="fdr_bh")[1]
    )
    source["model_label"] = source["model"].map(dict(zip(
        MODELS, ("MetaClock-physiological", "Baseline", "DNAm PhenoAge"), strict=True
    )))
    source["model_order"] = source["model"].map(MODELS.index)
    source["significance"] = source["bh_q_value"].map(star)
    columns = [
        "disease", "model", "control_n", "disease_n",
        "mean_difference_disease_minus_control", "welch_ttest_p_value", "accession",
        "bh_q_value", "disease_order", "disease_label", "model_label",
        "model_order", "significance",
    ]
    return source.sort_values(["disease_order", "model_order"])[columns].reset_index(drop=True)


def draw_heatmap(source: pd.DataFrame) -> plt.Figure:
    configure_style()
    ordered = source[["disease", "disease_label", "disease_order"]].drop_duplicates()
    ordered = ordered.sort_values("disease_order")
    disease_order = ordered["disease"].tolist()
    effects = source.pivot(index="disease", columns="model", values="mean_difference_disease_minus_control")
    q_values = source.pivot(index="disease", columns="model", values="bh_q_value")
    matrix = effects.loc[disease_order, list(MODELS)].to_numpy(float)
    q_matrix = q_values.loc[disease_order, list(MODELS)].to_numpy(float)
    figure, axis = plt.subplots(figsize=(90 / 25.4, 60 / 25.4))
    scaled_width_mm = (0.77 - 0.24) * 60 * 1.2
    left_mm = (90 - scaled_width_mm) / 2
    figure.subplots_adjust(left=left_mm / 90, right=(left_mm + scaled_width_mm) / 90,
                           bottom=0.30, top=0.94)
    cmap = LinearSegmentedColormap.from_list(
        "nature_diverging", ["#3C5488", "#F7F7F7", "#E64B35"], N=257
    )
    image = axis.imshow(matrix, cmap=cmap, vmin=-6, vmax=6, aspect="auto")
    axis.set_xticks(range(3), MODEL_LABELS, rotation=25, ha="right", fontsize=8)
    axis.set_yticks(range(7), ordered["disease_label"], fontsize=8)
    axis.set_ylabel("Disease")
    for row, column in np.ndindex(matrix.shape):
        stars = star(q_matrix[row, column])
        annotation = f"{matrix[row, column]:.1f}" + (f"\n{stars}" if stars else "")
        axis.text(column, row, annotation, ha="center", va="center",
                  color="#FFFFFF" if abs(matrix[row, column]) >= 3.9 else "#111111",
                  fontsize=6, linespacing=0.9)
    axis.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    axis.set_yticks(np.arange(-0.5, 7, 1), minor=True)
    axis.grid(which="minor", color="#F7F7F7", linewidth=0.35)
    axis.tick_params(which="minor", bottom=False, left=False)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.055, pad=0.04, shrink=0.9)
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor("face")
    colorbar.set_ticks([-6, -4, -2, 0, 2, 4, 6])
    colorbar.set_label("Δ age-residualized score")
    colorbar.ax.tick_params(labelsize=8)
    colorbar.outline.set_linewidth(0.2)
    return figure


def render_figure4_external_disease(
    output_dir: Path = OUTPUT_DIR, inputs: tuple[Path, ...] = INPUTS,
) -> tuple[Path, Path, Path]:
    source = build_source(inputs)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_path = output_dir / f"{STEM}_source_data.csv"
    source.to_csv(source_path, index=False)
    pdf_path, svg_path = save_vector_pair(draw_heatmap(source), output_dir, STEM)
    return pdf_path, svg_path, source_path


def main() -> int:
    render_figure4_external_disease()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
