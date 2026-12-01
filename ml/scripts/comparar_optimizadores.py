"""Compara los experimentos AdamW y SGD a partir de sus results.csv."""
import csv
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs" / "train"
TOTAL = 30
P, R = "metrics/precision(B)", "metrics/recall(B)"
M50, M95 = "metrics/mAP50(B)", "metrics/mAP50-95(B)"


def leer(nombre):
    with (RUNS / nombre / "results.csv").open(encoding="utf-8") as f:
        return [{k.strip(): float(v) for k, v in fila.items()}
                for fila in csv.DictReader(f)]


def main():
    print("\nPOCAR - COMPARACION DE OPTIMIZADORES (VALIDACION)")
    print("-" * 74)
    print(f"{'Modelo':<8}{'Epocas':>8}{'Mejor ep.':>11}{'Precision':>11}"
          f"{'Recall':>10}{'mAP@50':>10}{'mAP@50:95':>12}")
    for nombre, carpeta in (("AdamW", "yolo11n_base-5"),
                            ("SGD", "yolo11n_sgd")):
        filas = leer(carpeta)
        m = max(filas, key=lambda f: f[M95])
        print(f"{nombre:<8}{len(filas):>5}/{TOTAL}{int(m['epoch']):>11}"
              f"{m[P]:>11.5f}{m[R]:>10.5f}{m[M50]:>10.5f}{m[M95]:>12.5f}")
        if int(filas[-1]["epoch"]) < TOTAL:
            print("        ^ SIN COMPLETAR 30 EPOCAS")
    print("-" * 74)


if __name__ == "__main__":
    main()
