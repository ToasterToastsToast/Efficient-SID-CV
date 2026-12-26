#!/usr/bin/env python3
"""Measure 8-connected strokes and enclosed holes in irregular-ring outputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


ROOT = Path(__file__).resolve().parent
DEFAULT_RUNS = ROOT.parents[2] / "outputs" / "custom_retarget" / "runs.csv"
BACKGROUND = np.array((24, 34, 44), dtype=np.int16)
EIGHT = np.ones((3, 3), dtype=np.uint8)
FOUR = np.array(((0, 1, 0), (1, 1, 1), (0, 1, 0)), dtype=np.uint8)
FIELDS = (
    "case_id", "seed", "stage", "image_path", "width", "height",
    "foreground_pixels", "stroke_components", "closed_strokes",
    "open_strokes", "multi_hole_strokes", "total_holes", "center_markers", "tiny_fragments",
)


def inspect_image(path, threshold, min_pixels):
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
    distance = np.max(np.abs(rgb - BACKGROUND), axis=2)
    foreground = distance >= threshold
    components, component_count = ndimage.label(foreground, structure=EIGHT)
    sizes = np.bincount(components.ravel(), minlength=component_count + 1)
    closed = open_count = multi_hole = total_holes = 0
    for component_id in range(1, component_count + 1):
        if sizes[component_id] < min_pixels:
            continue
        locations = np.where(components == component_id)
        top, bottom = locations[0].min(), locations[0].max() + 1
        left, right = locations[1].min(), locations[1].max() + 1
        crop = components[top:bottom, left:right] == component_id
        enclosed = ndimage.binary_fill_holes(crop, structure=FOUR) & ~crop
        _, holes = ndimage.label(enclosed, structure=FOUR)
        total_holes += holes
        if holes == 0:
            open_count += 1
        elif holes == 1:
            closed += 1
        else:
            multi_hole += 1
    large = int(np.count_nonzero(sizes[1:] >= min_pixels))
    return {
        "width": rgb.shape[1], "height": rgb.shape[0],
        "foreground_pixels": int(foreground.sum()),
        "stroke_components": large, "closed_strokes": closed,
        "open_strokes": open_count, "multi_hole_strokes": multi_hole,
        "total_holes": total_holes,
        "center_markers": int(np.count_nonzero((sizes[1:] > 0) & (sizes[1:] <= 2))),
        "tiny_fragments": int(np.count_nonzero((sizes[1:] > 2) & (sizes[1:] < min_pixels))),
    }


def collect(args):
    manifest = json.loads((ROOT / "irregular_manifest.json").read_text(encoding="utf-8"))
    cases = {case["id"]: case for case in manifest["cases"]}
    records = []
    for case_id, case in cases.items():
        path = ROOT / case["file"]
        records.append((case_id, "", "input", path))
    if args.runs.exists():
        with args.runs.open(newline="", encoding="utf-8-sig") as stream:
            for run in csv.DictReader(stream):
                if run["case_id"] not in cases or run["status"] != "ok":
                    continue
                records.append((run["case_id"], run["seed"], "output", Path(run["output_path"])))
    results = []
    for case_id, seed, stage, path in records:
        if not path.is_absolute():
            path = ROOT.parents[2] / path
        if not path.exists():
            raise SystemExit(f"找不到图像：{path}")
        results.append({
            "case_id": case_id, "seed": seed, "stage": stage,
            "image_path": str(path),
            **inspect_image(path, args.threshold, args.min_pixels),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description="不规则环的连通性与闭合性初筛")
    parser.add_argument("--runs", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--output", type=Path, default=ROOT.parents[2] / "outputs" / "irregular_rings" / "topology.csv")
    parser.add_argument("--threshold", type=int, default=50, help="与背景 RGB 的最大通道差阈值")
    parser.add_argument("--min-pixels", type=int, default=6, help="小于此面积的分量计作碎片")
    args = parser.parse_args()
    if not 1 <= args.threshold <= 255 or args.min_pixels < 1:
        parser.error("threshold 应在 1–255 内，min-pixels 应大于零")
    results = collect(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)
    for row in results:
        print(f"{row['case_id']} {row['stage']} seed={row['seed'] or '-'}: "
              f"闭合={row['closed_strokes']} 开放={row['open_strokes']} "
              f"多孔={row['multi_hole_strokes']} 中心点={row['center_markers']} "
              f"碎片={row['tiny_fragments']}")
    print(f"已保存：{args.output}")


if __name__ == "__main__":
    main()
