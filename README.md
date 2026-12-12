# Disaster classification and building damage assessment

Course project comparing engineered features and logistic regression for disaster type (Task A) and Hurricane Matthew damage levels (Task B), with CNN comparisons for Task A.

## Contents

- `cv_eda_starter.ipynb`: exploratory analysis and saved outputs.
- `cv_model_starter.ipynb`: model experiments, compact Task B result tables, and prediction export.
- `paper/`: current Overleaf LaTeX source, references, style files, and five paper figures.
- `figures/paper_*.png` and `.pdf`: local copies of the paper figures.
- `scripts/create_paper_figures.py`: recreates milestone-style EDA figures from the course data and plots the recorded model results. It does not retrain models; result values reflect the saved notebook runs.
- `test_images_hurricane-matthew_predictions.csv`: 66 predictions from the selected nine-feature model (`C=3`, no weighting), with a `pred` header.

## Run the notebooks

Use Python 3.11 and install the packages in `requirements.txt` in an isolated environment. Open the notebooks with a Jupyter client and use that environment as the kernel. Run from the repository root.

The raw course dataset is intentionally excluded. Obtain it through the authorized course source and place it under:

```text
_shared/bcourses-1557790-readonly/satellite-image-data/
  hurricane-matthew/{train_images.npz,train_labels.npy,index.csv}
  midwest-flooding/{train_images.npz,train_labels.npy,index.csv}
  socal-fire/{train_images.npz,train_labels.npy,index.csv}
  test_images_flooding-fire.npz
  test_images_hurricane-matthew.npz
```

Keep the included `data_utils.py` and `feature_utils.py` in `fa26-student/grad_proj/`. The notebooks configure their import paths automatically. Run the EDA notebook and then the model notebook in order; Task B can also run after shared setup without executing Task A. The CNN search can take several minutes on CPU.

Task B uses seed 42, an 80/20 stratified split, and five training folds. The nine-feature `C=2` model wins CV (weighted F1 0.6642). The requested submission uses `C=3` (CV 0.6577; retrospective held-out 0.6256). The repeatedly inspected holdout is not an independent final test. Class 2 remains poorly identified.

The latest GitHub Task A powers-of-ten C grid is preserved. The rejected 15-feature LBP study remains in Git history rather than the cleaned notebook.

## Recreate figures and compile the paper

Run `python scripts/create_paper_figures.py` from the repository root with the course data available. This writes PNG/PDF figures under `figures/`; copy updated PDFs to `paper/figures/` when revising the LaTeX report.

Compile `paper/main.tex` in Overleaf, or run PDFLaTeX, BibTeX, and PDFLaTeX twice from `paper/`. The transferred Overleaf version compiled with no errors or warnings. The paper preserves its reported Task A study; consult the notebook for later Task A updates.

No credentials, private course archives, local settings, or authentication files are needed in GitHub.
