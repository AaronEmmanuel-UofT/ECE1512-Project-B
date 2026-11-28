# ECE1512 Project B in PyCharm

This portable package includes source code, notebooks, selected saved models, results and the report. Download and prepare the public dataset using README.md. A Python environment and the 2.1 GB dataset are not bundled. The PyCharm run configurations described below apply to Aaron’s configured local project; use the terminal commands in README.md on another computer.

## Open and run

Open this folder in PyCharm. Select **01 View saved results** in the run menu and click the green Run button. This prints the completed experiment results without retraining.

Available run configurations:

| Configuration | What it does |
|---|---|
| 01 View saved results | Prints measured restoration and compression results |
| 02 Verify implementation | Checks metrics, gradients, file rates and decoding |
| 03 Run restoration pilot | Trains a small new model and evaluates validation data |
| 04 Train full restoration | Runs ten epochs on all training data; selects on validation |
| 05 Run compression ablations | Runs a new six-configuration training and test study |
| 06 Rebuild report PDF | Regenerates the report from the original saved final results |

New training runs go into timestamped folders under `runs/user_runs/`. They do not overwrite the completed experiments. The full compression study includes all six runs and can take several minutes or longer depending on hardware. The report configuration summarizes the original completed study, not a newly created study folder.

## Where the code is

- `jpeg_restoration_notebook/model.py`: residual CNN.
- `jpeg_restoration_notebook/solution.py`: L1 loss and notebook training step.
- `jpeg_restoration_notebook/metrics.py`: PSNR and SSIM implemented in PyTorch.
- `dnn_compression_notebook/quantization.py`: differentiable codebook assignment.
- `dnn_compression_notebook/model.py`: the course-provided simplified RDVQ architecture.
- `dnn_compression_notebook/codec.py`: encoding integer indices and decoding saved files.
- `dnn_compression_notebook/comparison.py`: JPEG comparison and complete-file BPP.
- `run_restoration.py`, `evaluate_restoration.py`, `run_compression.py`: experiment drivers.
- `project_cli.py`: the entry point used by the PyCharm run configurations.

Open either `.ipynb` notebook to inspect the guided version. Select this project's `.venv` interpreter as the kernel if PyCharm asks. Restart the notebook kernel when switching between the two notebook modules because their helper files share names such as `model.py` and `metrics.py`.

## Saved outputs

- `RESULTS_SUMMARY.md`: concise measured-results tables.
- `runs/restoration_full/test_evaluation/`: restoration metrics and image comparisons.
- `runs/compression_study/`: all six compression configurations, bitstreams, figures and selected models.
- `report/Project_B_Report.pdf`: IEEE-style report.
- `report/Project_B_Report.tex`: editable LaTeX source.

## Terminal alternative

```bash
source .venv/bin/activate
python project_cli.py results
python project_cli.py verify
python project_cli.py restoration-pilot
```

The coursework scope is the course-provided simplified RDVQ implementation. Its differences from the published model are explained in the report. The report includes the repository link. Grant graders access to the private repository before submitting.
