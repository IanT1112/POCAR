"""Compara el modelo ONNX de Streamlit con el original de PyTorch (validacion)."""
import statistics
import sys
import time

import numpy as np
from PIL import Image
from ultralytics import YOLO

from analizar_sesgos import PESOS, RAIZ, UMBRAL, cargar, iou

sys.path.insert(0, str(RAIZ / "streamlit_app"))
from detector import Detector  # noqa: E402


def resumen(preds, datos):
    tp = fp = n = 0
    for pred, (_, cajas) in zip(preds, datos):
        libres = set(range(len(cajas)))
        n += len(cajas)
        for _, b in pred:
            j = max(libres, key=lambda k: iou(b, cajas[k]), default=None)
            if j is not None and iou(b, cajas[j]) >= 0.5:
                libres.remove(j)
                tp += 1
            else:
                fp += 1
    p, r = tp / (tp + fp), tp / n
    return len([x for q in preds for x in q]), p, r, 2 * p * r / (p + r)


def main():
    datos = cargar()
    torch_m, onnx_m = YOLO(str(PESOS)), Detector(RAIZ / "streamlit_app/pocar_v1.onnx")
    pt, ox, tiempos, dif, iguales = [], [], [], [], 0
    for ruta, _ in datos:
        img = Image.open(ruta).convert("RGB")
        a, h = img.size
        esc = [a, h, a, h]
        b = torch_m.predict(img, imgsz=640, conf=UMBRAL, device="cpu", verbose=False)[0].boxes
        x = sorted(zip(b.conf.tolist(), b.xyxyn.tolist()), reverse=True)
        t = time.perf_counter()
        y = onnx_m.predecir(np.asarray(img), UMBRAL)
        tiempos.append((time.perf_counter() - t) * 1000)
        y = [(c, [v / e for v, e in zip(k, esc)]) for c, k in y]
        iguales += len(x) == len(y) and all(iou(i[1], j[1]) > 0.95 for i, j in zip(x, y))
        if len(x) == len(y):
            dif += [abs(i[0] - j[0]) for i, j in zip(x, y)]
        pt.append(x)
        ox.append(y)
    print("\nPOCAR - EQUIVALENCIA PYTORCH / ONNX (VALIDACION)")
    print("-" * 62)
    print(f"{'Modelo':<10}{'Detecciones':>13}{'Precision':>12}{'Recall':>10}{'F1':>10}")
    for nombre, q in (("PyTorch", pt), ("ONNX", ox)):
        d, p, r, f = resumen(q, datos)
        print(f"{nombre:<10}{d:>13}{p:>12.4f}{r:>10.4f}{f:>10.4f}")
    print("-" * 62)
    print(f"Imagenes con las mismas detecciones: {iguales} de {len(datos)}")
    print(f"Diferencia maxima de confianza: {max(dif):.6f}")
    print(f"Tiempo mediano de ONNX en CPU: {statistics.median(tiempos):.1f} ms")


if __name__ == "__main__":
    main()
