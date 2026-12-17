"""Keep the notebook compatible with the local nbconvert version."""

from pathlib import Path
import nbformat

path = Path(__file__).resolve().parents[1] / "Integrated_Grasp_Transfer.ipynb"
notebook = nbformat.read(path, as_version=4)
for cell in notebook.cells:
    cell.pop("id", None)
nbformat.write(notebook, path)
print("Normalized notebook cell metadata")
