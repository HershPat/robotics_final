"""Export the integrated notebook's code cells as a readable submission PDF."""
from pathlib import Path
import json
import textwrap

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Integrated_Grasp_Transfer.ipynb"
OUTPUT = ROOT / "submission_package" / "documents" / "CODE.pdf"


def code_lines():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    lines = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        for line in source.splitlines() or [""]:
            lines.extend(textwrap.wrap(line, width=108, replace_whitespace=False) or [""])
        lines.append("")
    return lines


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    lines = code_lines()
    with PdfPages(OUTPUT) as pdf:
        for start in range(0, len(lines), 54):
            page_lines = lines[start : start + 54]
            fig = plt.figure(figsize=(8.5, 11))
            fig.patch.set_facecolor("white")
            fig.text(
                0.05,
                0.98,
                "\n".join(page_lines),
                family="DejaVu Sans Mono",
                fontsize=6.5,
                va="top",
                linespacing=1.15,
            )
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    print(f"Wrote {OUTPUT} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
