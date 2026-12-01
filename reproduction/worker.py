"""One isolated pipeline stage, launched by python -m reproduction."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import torch
from threadpoolctl import threadpool_limits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("args", nargs="*")
    a = p.parse_args()
    cfg = json.loads(a.config.read_text())
    root = Path(cfg["root"])
    torch.set_num_threads(1)
    from reproduction import tracking, navigation

    simple = {
        "tracking_evaluate": tracking.evaluate,
        "tracking_decoding": tracking.decoding,
        "tracking_interventions": tracking.interventions,
        "figure2": tracking.figure2,
        "figure3": tracking.figure3,
        "tracking_appendix": tracking.appendix,
    }
    with threadpool_limits(limits=1):
        if a.stage == "tracking_train":
            outputs = tracking.train(cfg, int(a.args[0]), a.args[1])
        elif a.stage in simple:
            outputs = simple[a.stage](cfg)
        elif a.stage == "figure1":
            source = Path(__file__).resolve().parents[1] / "scripts/figure1.tex"
            subprocess.run(
                [
                    "pdflatex",
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    "-output-directory=" + str(root / "figures"),
                    str(source),
                ],
                check=True,
            )
            outputs = [root / "figures/figure1.pdf"]
        else:
            outputs = navigation.run(a.stage, cfg, a.args)
    outputs = [Path(f).resolve() for f in outputs]
    if not outputs or not all(p.is_file() and p.stat().st_size for p in outputs):
        raise ValueError("Stage did not produce all required outputs")
    # Every smoke plot is visibly marked; statistical validity is never implied.
    if cfg["profile"] == "smoke":
        import pymupdf

        for path in outputs:
            if path.suffix == ".pdf" and path.is_relative_to(root / "figures"):
                source = pymupdf.open(path)
                doc = pymupdf.open()
                for i, original in enumerate(source):
                    page = doc.new_page(
                        width=original.rect.width, height=original.rect.height + 18
                    )
                    page.show_pdf_page(
                        pymupdf.Rect(
                            0, 18, original.rect.width, original.rect.height + 18
                        ),
                        source,
                        i,
                    )
                    page.insert_text(
                        (8, 11),
                        "SMOKE TEST - reduced training/cohort; not manuscript results",
                        fontsize=7,
                        color=(0.7, 0, 0),
                    )
                blob = doc.tobytes(garbage=4, deflate=True)
                if path.with_suffix(".png").exists():
                    doc[0].get_pixmap(matrix=pymupdf.Matrix(2, 2)).save(
                        path.with_suffix(".png")
                    )
                doc.close()
                source.close()
                path.write_bytes(blob)
    a.receipt.write_text(json.dumps([str(p) for p in outputs], indent=2))


if __name__ == "__main__":
    main()
