"""Latencia de inferencia por imagen en GPU y CPU (100 imagenes de validacion)."""
import statistics
import time
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

RAIZ = Path(__file__).resolve().parents[1]
IMAGENES = sorted((RAIZ / "ml/dataset_preparado/valid/images").glob("*.jpg"))[:100]


def main():
    print("\nPOCAR - LATENCIA DE INFERENCIA (100 imagenes, 640 px)")
    print("-" * 56)
    print(f"{'Dispositivo':<14}{'Mediana (ms)':>14}{'p95 (ms)':>12}{'Imag./s':>12}")
    for nombre, disp in (("GPU RTX 3050", 0), ("CPU", "cpu")):
        modelo = YOLO(str(RAIZ / "backend/models/pocar_v1.pt"))
        fotos = [Image.open(p).convert("RGB") for p in IMAGENES]
        for f in fotos[:10]:  # calentamiento
            modelo.predict(f, imgsz=640, conf=0.324, device=disp, verbose=False)
        t = []
        for f in fotos:
            a = time.perf_counter()
            modelo.predict(f, imgsz=640, conf=0.324, device=disp, verbose=False)
            t.append((time.perf_counter() - a) * 1000)
        med = statistics.median(t)
        print(f"{nombre:<14}{med:>14.1f}{sorted(t)[94]:>12.1f}{1000 / statistics.mean(t):>12.1f}")
    print("-" * 56)


if __name__ == "__main__":
    main()
