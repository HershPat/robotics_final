"""Export the integrated notebook's code cells as a readable submission PDF."""
from pathlib import Path
import json
import textwrap

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Comment, Keyword, Name, Number, String


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Integrated_Grasp_Transfer.ipynb"
OUTPUT = ROOT / "submission_package" / "documents" / "CODE.pdf"


def token_color(token_type):
    if token_type in Keyword:
        return "#174a8b"
    if token_type in String:
        return "#087f5b"
    if token_type in Comment:
        return "#777777"
    if token_type in Number:
        return "#9c36b5"
    if token_type in Name.Function:
        return "#9a3412"
    return "#202124"


def code_lines():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    lines = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        current = []
        for token_type, value in lex(source, PythonLexer()):
            color = token_color(token_type)
            parts = value.split("\n")
            for index, part in enumerate(parts):
                if part:
                    current.append((part, color))
                if index < len(parts) - 1:
                    lines.append(current)
                    current = []
        if current or not source:
            lines.append(current)
        lines.append([])
    wrapped = []
    for line in lines:
        if not line:
            wrapped.append([])
            continue
        row = []
        length = 0
        for text, color in line:
            while text:
                room = 92 - length
                piece, text = text[:room], text[room:]
                if piece:
                    row.append((piece, color))
                    length += len(piece)
                if length == 92:
                    wrapped.append(row)
                    row, length = [], 0
        wrapped.append(row)
    return wrapped


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    lines = code_lines()
    with PdfPages(OUTPUT) as pdf:
        for start in range(0, len(lines), 46):
            page_lines = lines[start : start + 46]
            fig = plt.figure(figsize=(8.5, 11))
            fig.patch.set_facecolor("white")
            line_height = 0.0195
            # Light notebook-style cells behind each group of code lines.
            run_start = None
            for row, segments in enumerate(page_lines + [[]]):
                if segments and run_start is None:
                    run_start = row
                if not segments and run_start is not None:
                    top = 0.975 - run_start * line_height + 0.006
                    bottom = 0.975 - (row - 1) * line_height - 0.012
                    fig.patches.append(Rectangle(
                        (0.035, bottom), 0.93, top - bottom,
                        transform=fig.transFigure, facecolor="#f7f8fa",
                        edgecolor="#d8dde5", linewidth=0.6, zorder=0,
                    ))
                    fig.text(0.018, 0.965 - run_start * line_height,
                             "In [ ]:", family="DejaVu Sans Mono", fontsize=6.8,
                             va="top", color="#6b7280")
                    run_start = None
            for row, segments in enumerate(page_lines):
                x = 0.05
                y = 0.965 - row * line_height
                for text, color in segments:
                    fig.text(x, y, text, family="DejaVu Sans Mono", fontsize=7.6,
                             va="top", color=color)
                    x += 0.00655 * len(text)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    print(f"Wrote {OUTPUT} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
