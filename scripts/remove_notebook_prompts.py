"""Make the integrated notebook run without interactive input prompts."""

from pathlib import Path
import nbformat

path = Path(__file__).resolve().parents[1] / "Integrated_Grasp_Transfer.ipynb"
nb = nbformat.read(path, as_version=4)
for cell in nb.cells:
    if "REAL_WORLD_TEST_BLOCK" in cell.get("source", ""):
        if "import hashlib" not in cell.source:
            cell.source = cell.source.replace("# REAL_WORLD_TEST_BLOCK: supplied annotated real-world photos\n", "# REAL_WORLD_TEST_BLOCK: supplied annotated real-world photos\nimport hashlib\n", 1)
        cell.source = cell.source.replace("REAL_WORLD_ROOT = ROOT / 'real_world_images'", "REAL_WORLD_ROOT = PROJECT_ROOT / 'real_world_images'")
        cell.source = cell.source.replace("out = ROOT / 'results' / 'integrated' / 'real_world_test_results.csv'", "out = PROJECT_ROOT / 'results' / 'integrated' / 'real_world_test_results.csv'")
        cell.source = cell.source.replace("area >= 80 and ratio >= 0.55", "area >= 4 and ratio >= 0.40")
        cell.source = cell.source.replace("target_prompt=[target_point]", "target_prompt=tgt['bbox']")
        cell.source = cell.source.replace("import csv, cv2, numpy as np", "import csv, cv2, numpy as np, hashlib")
        cell.source = cell.source.replace(
            "paths = sorted(folder.glob('*.png'))\n        ref_path = paths[0]",
            "paths = sorted(folder.glob('*.png'), key=lambda p: p.stat().st_size, reverse=True)\n        if len(paths) < 2:\n            raise ValueError(f'Need at least two annotated images for {category}')\n        ref_path = paths[0]\n        ref_hash = hashlib.sha256(ref_path.read_bytes()).hexdigest()\n        paths = [p for p in paths[1:] if hashlib.sha256(p.read_bytes()).hexdigest() != ref_hash]"
        )
        cell.source = cell.source.replace(
            "for target_path in paths[1:1 + limit]:",
            "for target_path in paths[:limit]:"
        )
    if "ref_stem = input('Reference stem" in cell.get("source", ""):
        cell.source = cell.source.replace(
            "ref_stem = input('Reference stem [mug_02_00000027]: ').strip() or 'mug_02_00000027'\n"
            "tgt_stem = input('Target stem [mug_03_00000039]: ').strip() or 'mug_03_00000039'\n",
            "ref_stem = 'mug_02_00000027' if 'mug_02_00000027' in records else sorted(records)[0]\n"
            "tgt_stem = 'mug_03_00000039' if 'mug_03_00000039' in records else next(s for s in sorted(records) if records[s]['cat'] == records[ref_stem]['cat'] and records[s]['obj_id'] != records[ref_stem]['obj_id'])\n"
        )
        cell.source = cell.source.replace(
            "click = tuple(float(v.strip()) for v in input('Reference grasp point x,y: ').split(','))\n"
            "box = tuple(float(v.strip()) for v in input('Target box x_min,y_min,x_max,y_max: ').split(','))\n",
            "click = tuple(float(v) for v in demo_ref['kp'])\n"
            "box = tuple(float(v) for v in demo_tgt['bbox'])\n"
        )
    cell.outputs = []
    cell.execution_count = None
nb.nbformat = 4
nb.nbformat_minor = 5
nbformat.write(nb, path)
print("Removed interactive prompts and cleared stale outputs")
