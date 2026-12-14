"""Smoke-test the Streamlit app's own prediction functions (no browser needed).

Imports ``streamlit_app`` and calls the exact helpers used by the UI on real
held-out images: PIL image -> tensor -> MobileNetV3 -> fusion prediction.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit_app as app
from PIL import Image

from src import config, data as d

RESULTS = Path(r"C:/Users/HP/Desktop/projet2000/results")


def main() -> None:
    load = app.load_all()
    records = d.build_records(d.load_metadata())
    _, _, test_idx = d.patient_level_split(records)

    print("[app] loaded artifacts:", sorted(load["fusions"]))
    assert set(load["fusions"]) == {
        ("image", "tabular"),
        ("image", "text"),
        ("tabular", "text"),
        ("image", "tabular", "text"),
    }, "not all fusion heads were loaded"

    shown = 0
    for i in test_idx:
        rec = records[i]
        path = d.resolve_image_path(rec["img_id"])
        assert path is not None
        pil_img = Image.open(path)
        tab_emb, _ = app.tabular_embedding(load, rec)
        txt_emb, _ = app.text_embedding(load, rec)
        img_emb = app.image_embedding(load, pil_img)
        assert img_emb.shape == (1, config.EMB_IMAGE_DIM)
        assert tab_emb.shape == (1, config.EMB_TAB_DIM)
        assert txt_emb.shape == (1, config.EMB_TXT_DIM)

        combo, pred, probs = app.fusion_predict(
            load, {"image": img_emb, "tabular": tab_emb, "text": txt_emb}
        )
        assert combo == ("image", "tabular", "text")
        assert probs.shape == (config.NUM_CLASSES,)
        assert abs(float(probs.sum()) - 1.0) < 1e-4
        print(
            f"[app] {rec['img_id']}: true={rec['diagnostic']} "
            f"fusion={config.CLASS_NAMES[pred]} p={probs.max():.4f}"
        )
        shown += 1
        if shown >= 4:
            break

    # also verify the tabular+text fallback used when no image is uploaded
    combo2, pred2, probs2 = app.fusion_predict(load, {"tabular": tab_emb, "text": txt_emb})
    assert combo2 == ("tabular", "text")
    assert abs(float(probs2.sum()) - 1.0) < 1e-4
    print(f"[app] fallback without image -> {config.CLASS_NAMES[pred2]} (p={probs2.max():.4f})")
    print("[app] OK - Streamlit prediction path works for all modalities and the fallback")


if __name__ == "__main__":
    main()
