"""Import the exact 90-view project subset without touching saved results.

Usage:
    python scripts/import_assets.py --dataset-zip PATH --sam-checkpoint PATH
    python scripts/import_assets.py --verify
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "dataset"
MODEL_ROOT = PROJECT_ROOT / "models"
SAM_NAME = "sam_vit_b_01ec64.pth"
NAME_RE = re.compile(
    r"^(?P<stem>.+_\d{8})_(?P<kind>rgbd|rgb|keypoint|labelid|label|mask)"
    r"\.(?P<ext>jpg|jpeg|png|txt|mat)$",
    re.IGNORECASE,
)


def selected_stems() -> set[str]:
    notebook = json.loads(
        (PROJECT_ROOT / "Harini_SAM_SIFT_Implementation.ipynb").read_text(encoding="utf-8")
    )
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if "SELECTED_STEMS" not in source:
            continue
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "SELECTED_STEMS"
                for target in node.targets
            ):
                stems = ast.literal_eval(node.value)
                if len(stems) != 90:
                    raise ValueError(f"Expected 90 selected stems, found {len(stems)}")
                return stems
    raise ValueError("SELECTED_STEMS was not found in Harini's original notebook")


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def member_catalog(archive: zipfile.ZipFile, stems: set[str]) -> dict[str, dict[str, zipfile.ZipInfo]]:
    catalog: dict[str, dict[str, zipfile.ZipInfo]] = {stem: {} for stem in stems}
    for info in archive.infolist():
        if info.is_dir():
            continue
        # Some Colab ZIPs stored Windows backslashes inside member names.
        basename = info.filename.replace("\\", "/").rsplit("/", 1)[-1]
        match = NAME_RE.fullmatch(basename)
        if not match or match["stem"] not in stems:
            continue
        stem = match["stem"]
        kind = match["kind"].lower()
        slot = "image" if kind in ("rgb", "rgbd") else "keypoint" if kind == "keypoint" else "label"
        current = catalog[stem].get(slot)
        if current is None:
            catalog[stem][slot] = info
            continue
        current_name = current.filename.replace("\\", "/").rsplit("/", 1)[-1].lower()
        priority = {"rgb": 2, "rgbd": 1, "keypoint": 1,
                    "label": 3, "labelid": 2, "mask": 1}
        current_kind = NAME_RE.fullmatch(current_name)["kind"].lower()
        if priority[kind] > priority[current_kind]:
            catalog[stem][slot] = info
        elif priority[kind] == priority[current_kind] and basename.lower() != current_name:
            raise ValueError(f"Ambiguous {slot} files for {stem}")
    return catalog


def import_dataset(zip_path: Path, stems: set[str]) -> None:
    with zipfile.ZipFile(zip_path) as archive:
        catalog = member_catalog(archive, stems)
        missing = {stem: sorted({"image", "keypoint", "label"} - set(files))
                   for stem, files in catalog.items() if len(files) != 3}
        if missing:
            preview = list(missing.items())[:8]
            raise ValueError(f"ZIP lacks required files for {len(missing)} views; examples: {preview}")
        for stem, files in sorted(catalog.items()):
            object_id = stem.rsplit("_", 1)[0]
            target_dir = DATA_ROOT / object_id
            target_dir.mkdir(parents=True, exist_ok=True)
            for info in files.values():
                name = info.filename.replace("\\", "/").rsplit("/", 1)[-1]
                target = target_dir / name
                if target.exists():
                    with archive.open(info) as source:
                        hasher = hashlib.sha256()
                        for block in iter(lambda: source.read(1024 * 1024), b""):
                            hasher.update(block)
                    if digest(target) != hasher.hexdigest():
                        raise FileExistsError(f"Existing file differs; refusing to replace {target}")
                    continue
                with archive.open(info) as source, target.open("xb") as destination:
                    shutil.copyfileobj(source, destination)
    print(f"Imported {len(stems)} views into {DATA_ROOT}")


def import_checkpoint(source: Path) -> None:
    if source.stat().st_size < 100_000_000:
        raise ValueError("Checkpoint is unexpectedly small; verify the SAM ViT-B file")
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    target = MODEL_ROOT / SAM_NAME
    if target.exists():
        if digest(source) != digest(target):
            raise FileExistsError(f"Existing checkpoint differs; refusing to replace {target}")
    else:
        shutil.copy2(source, target)
    print(f"SAM checkpoint ready: {target}")


def verify(stems: set[str]) -> bool:
    missing = []
    for stem in sorted(stems):
        folder = DATA_ROOT / stem.rsplit("_", 1)[0]
        names = {p.name.lower() for p in folder.glob(f"{stem}_*")} if folder.is_dir() else set()
        for slot, pattern in (
            ("image", rf"{re.escape(stem)}_(rgb|rgbd)\.(jpg|jpeg|png)"),
            ("keypoint", rf"{re.escape(stem)}_keypoint\.txt"),
            ("label", rf"{re.escape(stem)}_(label|labelid|mask)\.(mat|png)"),
        ):
            if not any(re.fullmatch(pattern, name, re.IGNORECASE) for name in names):
                missing.append((stem, slot))
    checkpoint = MODEL_ROOT / SAM_NAME
    print(f"Dataset: {len(stems) * 3 - len(missing)}/{len(stems) * 3} required files present")
    print(f"SAM checkpoint: {'present' if checkpoint.is_file() else 'missing'}")
    if missing:
        print("Missing examples:", missing[:8])
    return not missing and checkpoint.is_file()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-zip", type=Path)
    parser.add_argument("--sam-checkpoint", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    stems = selected_stems()
    if args.dataset_zip:
        import_dataset(args.dataset_zip, stems)
    if args.sam_checkpoint:
        import_checkpoint(args.sam_checkpoint)
    return 0 if verify(stems) else 1


if __name__ == "__main__":
    sys.exit(main())
