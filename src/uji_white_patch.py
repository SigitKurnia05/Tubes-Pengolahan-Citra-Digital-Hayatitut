"""Uji ketahanan dengan normalisasi white balance white-patch (pelengkap notebook 05).

Membandingkan metode usulan tanpa dan dengan `wb="whitepatch"` pada skenario
gangguan yang sama dengan notebook 05. Model TIDAK dilatih ulang. Tidak menimpa
hasil notebook 05; luaran ditulis ke results/05b_ketahanan_white_patch.csv.

Pakai:
    python src/uji_white_patch.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore")
AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR / "src"))
import pipeline as pl  # noqa: E402


def main() -> int:
    paths = pl.resolve_paths(AKAR)
    df, imgs, y = pl.load_split(paths.splits_csv, paths.dataset, 8)
    te = (df.split == "test").values
    uji = [imgs[i] for i in te.nonzero()[0]]
    label = y[te]
    bundle = joblib.load(paths.model_bundle)
    rf, bounds, names = bundle["model"], bundle["bounds"], bundle["feature_names"]

    def f1(ims, cfg):
        x, n, *_ = pl.feature_matrix(ims, cfg, bounds, 8)
        assert n == names, "urutan fitur berubah"
        return float(f1_score(label, rf.predict(x), average="macro"))

    rows = []
    for nama, kind, nilai in pl.lighting_scenarios():
        ims = uji if kind is None else [pl.perturb(im, kind, nilai) for im in uji]
        rows.append({
            "kondisi": nama,
            "macroF1_usulan": f1(ims, pl.CFG_FULL),
            "macroF1_usulan_whitepatch": f1(ims, pl.CFG_FULL_WB),
        })
        print(f"{nama:<30} {rows[-1]['macroF1_usulan']:.4f} -> {rows[-1]['macroF1_usulan_whitepatch']:.4f}")
    tab = pd.DataFrame(rows)
    tab.to_csv(paths.results / "05b_ketahanan_white_patch.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
