"""Append an optional real-world test block to the integrated notebook."""

from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Integrated_Grasp_Transfer.ipynb"
MARKER = "REAL_WORLD_TEST_BLOCK"

SETUP = f'''# {MARKER}: supplied annotated real-world photos
RUN_REAL_WORLD_TEST = False
REAL_WORLD_LIMIT = 1  # one target per category for a quick check
REAL_WORLD_ROOT = ROOT / 'real_world_images'
REAL_WORLD_SOURCES = {{
    'hammer': REAL_WORLD_ROOT / 'hammergrasp',
    'mug': REAL_WORLD_ROOT / 'mugs_handle_targets',
    'spoon': REAL_WORLD_ROOT / 'spoons_handlegrasp',
}}

def _real_world_point_and_clean(path):
    """Read a red crosshair point and remove annotation pixels for inference."""
    arr = load_img(str(path))
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    red = cv2.inRange(hsv, np.array([0, 140, 100]), np.array([12, 255, 255]))
    red |= cv2.inRange(hsv, np.array([168, 140, 100]), np.array([179, 255, 255]))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(red)
    choices = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        ratio = min(w, h) / max(w, h)
        if area >= 80 and ratio >= 0.55 and w < arr.shape[1] * 0.25 and h < arr.shape[0] * 0.25:
            choices.append((ratio, area, centers[i]))
    if not choices:
        raise ValueError(f'No grasp crosshair found in {{path}}')
    point = tuple(float(v) for v in max(choices, key=lambda item: (item[0], item[1]))[2])
    red[:40, :190] = 255
    red = cv2.dilate(red, np.ones((5, 5), np.uint8), iterations=1)
    clean = cv2.cvtColor(cv2.inpaint(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), red, 5, cv2.INPAINT_TELEA), cv2.COLOR_BGR2RGB)
    return point, clean

def run_real_world_test(limit=REAL_WORLD_LIMIT):
    rows = []
    for category, folder in REAL_WORLD_SOURCES.items():
        paths = sorted(folder.glob('*.png'))
        ref_path = paths[0]
        ref_point, ref_img = _real_world_point_and_clean(ref_path)
        ref = {{'path': str(ref_path), 'kp': ref_point, 'bbox': np.array([0, 0, ref_img.shape[1]-1, ref_img.shape[0]-1], dtype=np.float32)}}
        for target_path in paths[1:1 + limit]:
            target_point, target_img = _real_world_point_and_clean(target_path)
            tgt = {{'path': str(target_path), 'kp': target_point, 'bbox': np.array([0, 0, target_img.shape[1]-1, target_img.shape[0]-1], dtype=np.float32)}}
            for method in ('SIFT', 'DINO', 'DINO+SAM'):
                try:
                    if method == 'SIFT':
                        pred, seconds, reason = sift_predict(ref_img, ref_point, target_img)
                    else:
                        pred, seconds, _, _ = dino_predict(ref, tgt, use_sam=(method == 'DINO+SAM'), ref_point=ref_point, target_prompt=[target_point], **BEST_DINO)
                        reason = ''
                    error = None if pred is None else float(np.linalg.norm(np.asarray(pred) - np.asarray(target_point)))
                    status = 'ok' if pred is not None else reason
                except Exception as exc:
                    pred, seconds, error, status = None, None, None, f'error: {{exc}}'
                rows.append({{'category': category, 'reference': ref_path.name, 'target': target_path.name, 'method': method, 'target_x': target_point[0], 'target_y': target_point[1], 'pred_x': None if pred is None else pred[0], 'pred_y': None if pred is None else pred[1], 'pixel_error': error, 'seconds': seconds, 'status': status}})
    out = ROOT / 'results' / 'integrated' / 'real_world_test_results.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'Wrote {{len(rows)}} rows to {{out}}')
    return pd.DataFrame(rows)

if RUN_REAL_WORLD_TEST:
    real_world_results = run_real_world_test()
'''

def main():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    if any(MARKER in cell.get('source', '') for cell in notebook.cells):
        print('Real-world test block already present')
        return
    notebook.cells.append(nbformat.v4.new_code_cell(SETUP))
    nbformat.write(notebook, NOTEBOOK)
    print('Added optional real-world test block')

if __name__ == '__main__':
    main()
