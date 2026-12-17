"""Use clean real-world photos as model inputs and marked files only as labels."""

from pathlib import Path
import nbformat

path = Path(__file__).resolve().parents[1] / "Integrated_Grasp_Transfer.ipynb"
nb = nbformat.read(path, as_version=4)
for cell in nb.cells:
    if "REAL_WORLD_TEST_BLOCK" not in cell.get("source", ""):
        continue
    s = cell.source
    s = s.replace("'hammer': REAL_WORLD_ROOT / 'hammergrasp',", "'hammer': (REAL_WORLD_ROOT / 'hammer', REAL_WORLD_ROOT / 'hammergrasp'),")
    s = s.replace("'mug': REAL_WORLD_ROOT / 'mugs_handle_targets',", "'mug': (REAL_WORLD_ROOT / 'mug', REAL_WORLD_ROOT / 'mugs_handle_targets'),")
    s = s.replace("'spoon': REAL_WORLD_ROOT / 'spoons_handlegrasp',", "'spoon': (REAL_WORLD_ROOT / 'spoon', REAL_WORLD_ROOT / 'spoons_handlegrasp'),")
    s = s.replace("for category, folder in REAL_WORLD_SOURCES.items():", "for category, (clean_folder, annotation_folder) in REAL_WORLD_SOURCES.items():")
    s = s.replace("paths = sorted(folder.glob('*.png'), key=lambda p: p.stat().st_size, reverse=True)", "paths = sorted(annotation_folder.glob('*.png'), key=lambda p: p.stat().st_size, reverse=True)")
    s = s.replace("ref_path = paths[0]\n        ref_hash", "ref_annotation = paths[0]\n        ref_path = next(clean_folder.glob(ref_annotation.stem.replace('_target', '') + '.*'))\n        ref_hash")
    s = s.replace("ref_point, ref_img = _real_world_point_and_clean(ref_path)", "ref_point, _ = _real_world_point_and_clean(ref_annotation)\n        ref_img = load_img(str(ref_path))")
    s = s.replace("paths = [p for p in paths[1:] if hashlib.sha256(p.read_bytes()).hexdigest() != ref_hash]", "paths = [p for p in paths[1:] if hashlib.sha256(next(clean_folder.glob(p.stem.replace('_target', '') + '.*')).read_bytes()).hexdigest() != ref_hash]")
    s = s.replace("for target_path in paths[:limit]:\n            target_point, target_img = _real_world_point_and_clean(target_path)", "for target_annotation in paths[:limit]:\n            target_path = next(clean_folder.glob(target_annotation.stem.replace('_target', '') + '.*'))\n            target_point, _ = _real_world_point_and_clean(target_annotation)\n            target_img = load_img(str(target_path))")
    cell.source = s
    cell.outputs = []
    cell.execution_count = None
nbformat.write(nb, path)
print("Updated real-world test to use clean input folders")
