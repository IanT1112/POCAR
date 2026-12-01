"""Resume las metricas de validacion del mejor modelo (AdamW, epoca 28)."""
import csv
from pathlib import Path

CSV = Path(__file__).resolve().parents[1] / "runs/train/yolo11n_base-5/results.csv"


def main():
    with CSV.open(encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    m = max(filas, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    p, r = float(m["metrics/precision(B)"]), float(m["metrics/recall(B)"])
    print("\nPOCAR - METRICAS DE VALIDACION (YOLO11n + AdamW)")
    print("-" * 48)
    print(f"Mejor epoca : {m['epoch']}")
    print(f"Precision   : {p:.5f}")
    print(f"Recall      : {r:.5f}")
    print(f"F1          : {2 * p * r / (p + r):.5f}")
    print(f"mAP@50      : {float(m['metrics/mAP50(B)']):.5f}")
    print(f"mAP@50:95   : {float(m['metrics/mAP50-95(B)']):.5f}")
    print("-" * 48)


if __name__ == "__main__":
    main()
