"""Recompute per-channel MAE against uniform horizontal bicubic resizing (Pillow 10.2.0)."""
from pathlib import Path
import csv
import io
import zipfile
import numpy as np
from PIL import Image

data = Path(__file__).resolve().parents[1] / "data"
with zipfile.ZipFile(data / "Efficient_SID_nine_OAC_288groups_9c3a7e.zip") as archive:
    runs = list(csv.DictReader(io.StringIO(archive.read("runs.csv").decode("utf-8-sig"))))
    assert len(runs) == len({(r["case"],r["seed"],r["arm"]) for r in runs}) == 864
    def read(name):
        return Image.open(io.BytesIO(archive.read(name))).convert("RGB")

    rows = []
    for case in dict.fromkeys(r["case"] for r in runs):
        original = read(f"{case}/input.jpg")
        w, h = original.size
        baseline = np.asarray(original.resize((w * 3 // 2, h), Image.Resampling.BICUBIC), dtype=np.int16)
        result = {"case": case}
        for arm in "OAC":
            matched = [r for r in runs if r["case"] == case and r["arm"] == arm]
            assert len(matched) == 32
            differences = []
            for run in matched:
                generated = np.asarray(read(run["output"]), dtype=np.int16)
                assert generated.shape == baseline.shape
                differences.append(np.abs(generated - baseline).mean())
            result[arm] = float(np.mean(differences))
        rows.append(result)
    assert len(rows) == 9
    rows.append({"case":"mean", **{a:float(np.mean([r[a] for r in rows])) for a in "OAC"}})
with (data / "uniform_mae.csv").open("w", encoding="utf-8", newline="") as out:
    writer = csv.DictWriter(out,fieldnames=["case","O","A","C"])
    writer.writeheader()
    writer.writerows(rows)
