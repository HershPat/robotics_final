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
    lines = [
        "Learning Where to Grasp",
        "Code listing from Integrated_Grasp_Transfer.ipynb",
        "",
        "This PDF contains the final integrated implementation. The original Harini and",
        "Roshana notebooks remain preserved separately in the project folder.",
        "",
    ]
    for number, cell in enumerate(notebook["cells"], start=1):
        if cell.get("cell_type") != "code":
            continue
        lines.extend([f"# --- code cell {number} ---", ""])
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
            fig.text(0.05, 0.97, "CODE — Integrated Grasp Transfer", fontsize=10, weight="bold", va="top")
            fig.text(0.95, 0.97, f"Page {start // 54 + 1}", fontsize=8, ha="right", va="top", color="#555555")
            fig.text(
                0.05,
                0.93,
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
