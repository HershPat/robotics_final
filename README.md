# Learning Where to Grasp

This project compares SIFT + RANSAC, DINOv2, and DINOv2 + SAM for transferring a reference grasp point to a different physical object in the same category. The evaluated categories are hammer, mug, and spoon.

## Project files

- `Harini_SAM_SIFT_Implementation.ipynb` and `Roshana_DINOv2_Implementation.ipynb` are the unchanged original notebooks.
- `Integrated_Grasp_Transfer.ipynb` is the working integration copy. New outputs go to `results/integrated/`; full sweeps and test evaluation require `RUN_EXPENSIVE_EXPERIMENTS = True`.
- `results/` contains the original saved CSVs and figures. `backups/pre_integration_2026-12-16/` preserves copies of both originals and their results.
- `PSEUDOCODE.md` is the independently authored pseudocode and is not modified by the integration work.

## Source assets

The 90 selected source views are now in `data/dataset/`, with an RGB image, grasp keypoint text file, and label mask for each view (270 files). They were imported from the supplied `dataset_subset 9.zip`. The SAM ViT-B checkpoint is in `models/sam_vit_b_01ec64.pth`; its SHA-256 is `EC2DF62732614E57411CDCF32A23FFDF28910380D03139EE0F4FCBE91EB8C912`. The two text files directly in `data/` are dataset manifests. The supplied annotated real-world photos are kept separately under `real_world_images/hammergrasp/`, `real_world_images/mugs_handle_targets/`, and `real_world_images/spoons_handlegrasp/`; they are for the real-world demo/testing set, not benchmark training or accuracy calculations.

To verify the imported files:

```powershell
python scripts/import_assets.py --verify
```

To reproduce this import on another machine with the original Colab dataset ZIP and SAM checkpoint:

```powershell
python scripts/import_assets.py --dataset-zip "C:\path\to\dataset_subset.zip" --sam-checkpoint "C:\path\to\sam_vit_b_01ec64.pth"
python scripts/import_assets.py --verify
```

The importer checks that all 90 views have an image, keypoint file, and mask before extracting. It writes to `data/dataset/<object_id>/` and `models/`, and refuses to overwrite different files. The integrated notebook also supports the existing Colab Drive dataset path and `SAM_CHECKPOINT_PATH` for an alternate local checkpoint path.

## Local execution

The project-local `.venv` uses the machine's existing PyTorch and scientific Python packages. OpenCV and the official `segment_anything` package were installed into this environment. Use `.venv\Scripts\python.exe` or select that interpreter in VS Code/Jupyter. On another machine, create an environment with PyTorch, NumPy, pandas, Matplotlib, SciPy, Pillow, OpenCV, and the official Segment Anything package before running the notebook. DINOv2 weights are cached locally in `models/torch_cache/` after the first model load.

The setup and method cells were checked locally on one development pair. A prompt-driven development-pair demo was saved to `results/integrated/demo_backup.png`. Full sweeps and the final test evaluation remain disabled by default; their original results are in `results/`.

The integrated notebook now includes a small real-world check using the supplied annotated hammer, mug, and spoon folders. It tests one target per category and writes `results/integrated/real_world_test_results.csv` when the notebook is run from the beginning.

For the easiest walkthrough, open `Integrated_Grasp_Transfer.ipynb` and run the cells in order. The markdown headings identify setup, dataset loading, SAM, SIFT, DINOv2, evaluation helpers, and the demo. Skip cells labeled Optional unless you are deliberately creating a new experiment record.

The current saved comparison used dataset-label bounding boxes as SAM prompts. Its accuracy metric is PCK at alpha 0.1, not a direct grasp-region occupancy metric. Its per-pair DINO/SAM times are measured after precomputation. Preserve these distinctions when presenting the existing results.
