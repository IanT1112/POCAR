"""Anexo: hiperparametros registrados por los dos experimentos."""
from pathlib import Path

import yaml

RUNS = Path(__file__).resolve().parents[1] / "runs" / "train"
CLAVES = ("epochs", "patience", "batch", "imgsz", "optimizer", "lr0", "lrf", "momentum",
          "weight_decay", "warmup_epochs", "box", "cls", "dfl", "seed", "deterministic",
          "amp", "workers", "cache", "mosaic", "hsv_h", "hsv_s", "hsv_v", "translate",
          "scale", "fliplr")


def main():
    a, s = (yaml.safe_load((RUNS / n / "args.yaml").read_text(encoding="utf-8"))
            for n in ("yolo11n_base-5", "yolo11n_sgd"))
    print("\nPOCAR - HIPERPARAMETROS (args.yaml)")
    print("-" * 44)
    print(f"{'Parametro':<18}{'AdamW':>13}{'SGD':>13}")
    for k in CLAVES:
        print(f"{k:<18}{str(a[k]):>13}{str(s[k]):>13}")
    print("-" * 44)


if __name__ == "__main__":
    main()
