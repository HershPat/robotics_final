"""Enable the optional real-world test block in the integrated notebook."""

from pathlib import Path
import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Integrated_Grasp_Transfer.ipynb"

notebook = nbformat.read(NOTEBOOK, as_version=4)
changed = False
for cell in notebook.cells:
    if "REAL_WORLD_TEST_BLOCK" in cell.get("source", ""):
        updated = cell.source.replace("RUN_REAL_WORLD_TEST = False", "RUN_REAL_WORLD_TEST = True", 1)
        if updated != cell.source:
            cell.source = updated
            changed = True
if changed:
    nbformat.write(notebook, NOTEBOOK)
    print("Enabled real-world test block")
else:
    print("Real-world test block was already enabled or was not found")
