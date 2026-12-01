"""Punto 8: sesgos por tamano/origen y sensibilidad a perturbaciones (validacion).

Umbral 0.324 (fijado en validacion), emparejamiento codicioso con IoU >= 0.50.
"""
import json
import re
import sys
from collections import defaultdict
from math import sqrt
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
BASE = RAIZ / "ml/dataset_preparado/valid"
PESOS = RAIZ / "ml/runs/train/yolo11n_base-5/weights/best.pt"
SALIDA = RAIZ / "ml/runs/analisis_sesgos.json"
UMBRAL, IOU = 0.324, 0.50


def origen(nombre):
    return re.match(r"[A-Za-z-]+", nombre).group()


def tamano(area_norm):
    a = area_norm * 640 * 640
    return "pequeno" if a < 32 ** 2 else "mediano" if a < 96 ** 2 else "grande"


def wilson(k, n):
    z, p = 1.96, k / n
    c, m = p + z * z / (2 * n), z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) / (1 + z * z / n), (c + m) / (1 + z * z / n)


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def cargar():
    datos = []
    for img in sorted((BASE / "images").iterdir()):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        cajas = []
        for l in (BASE / "labels" / f"{img.stem}.txt").read_text().splitlines():
            if l.strip():
                _, x, y, w, h = map(float, l.split())
                cajas.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        datos.append((img, cajas))
    return datos


def correr(modelo, datos, transformar=None):
    import cv2
    filas = []
    for img, cajas in datos:
        im = cv2.imread(str(img))
        if transformar:
            im = transformar(im)
        b = modelo.predict(im, imgsz=640, conf=UMBRAL, iou=0.7, device=0,
                           verbose=False)[0].boxes
        pred = [p for _, p in sorted(zip(b.conf.tolist(), b.xyxyn.tolist()), reverse=True)]
        libres = set(range(len(cajas)))
        fp = 0
        for p in pred:
            j = max(libres, key=lambda k: iou(p, cajas[k]), default=None)
            if j is not None and iou(p, cajas[j]) >= IOU:
                libres.remove(j)
            else:
                fp += 1
        filas.append((img.name, cajas, [k not in libres for k in range(len(cajas))], fp))
    return filas


def resumir(filas):
    tp = sum(sum(f[2]) for f in filas)
    n = sum(len(f[1]) for f in filas)
    fp = sum(f[3] for f in filas)
    p, r = tp / max(tp + fp, 1), tp / n
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9),
            "tp": tp, "fp": fp, "n": n}


def calcular():
    import cv2
    import numpy as np
    from ultralytics import YOLO

    modelo, datos = YOLO(str(PESOS)), cargar()

    def gris(i):
        return cv2.cvtColor(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)

    def contraste(i):
        return np.clip((i - i.mean()) * 0.4 + i.mean(), 0, 255).astype(np.uint8)

    pruebas = {
        "Original": None,
        "Sin color (grises)": gris,
        "Desenfoque": lambda i: cv2.GaussianBlur(i, (0, 0), 2),
        "Oscurecida al 40%": lambda i: (i * 0.4).astype(np.uint8),
        "Bajo contraste": contraste,
    }
    res = {"perturbaciones": {}}
    base = None
    for nombre, t in pruebas.items():
        filas = correr(modelo, datos, t)
        res["perturbaciones"][nombre] = resumir(filas)
        if t is None:
            base = filas

    tam = defaultdict(lambda: [0, 0])
    org = defaultdict(lambda: {"img": 0, "tp": 0, "n": 0, "fp": 0})
    for nombre, cajas, ok, fp in base:
        o = org[origen(nombre)]
        o["img"] += 1
        o["fp"] += fp
        o["tp"] += sum(ok)
        o["n"] += len(cajas)
        for c, k in zip(cajas, ok):
            t = tam[tamano((c[2] - c[0]) * (c[3] - c[1]))]
            t[0] += k
            t[1] += 1
    vac = [f for f in base if not f[1]]
    res["tamano"], res["origen"] = dict(tam), dict(org)
    res["vacias"] = {"img": len(vac), "con_fp": sum(f[3] > 0 for f in vac),
                     "fp": sum(f[3] for f in vac)}
    SALIDA.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def mostrar(d):
    print("\nPOCAR - SENSIBILIDAD DEL MODELO (VALIDACION, UMBRAL 0.324)")
    print("-" * 62)
    print(f"{'Condicion':<24}{'Precision':>11}{'Recall':>11}{'F1':>11}")
    for n, m in d["perturbaciones"].items():
        print(f"{n:<24}{m['precision']:>11.3f}{m['recall']:>11.3f}{m['f1']:>11.3f}")
    print("\nPOCAR - POSIBLES SESGOS (VALIDACION)")
    print("-" * 62)
    print(f"{'Tamano del bache':<24}{'Baches':>8}{'Recall':>9}{'IC 95%':>19}")
    for t in ("pequeno", "mediano", "grande"):
        if t in d["tamano"]:
            k, n = d["tamano"][t]
            a, b = wilson(k, n)
            ic = f"{a:.3f} - {b:.3f}"
            print(f"{t:<24}{n:>8}{k / n:>9.3f}{ic:>19}")
    print(f"\n{'Origen':<30}{'Imag.':>6}{'Baches':>8}{'Precis.':>9}{'Recall':>9}")
    for o, m in sorted(d["origen"].items(), key=lambda x: -x[1]["img"]):
        det = m["tp"] + m["fp"]
        p = f"{m['tp'] / det:.3f}" if det else "-"
        r = f"{m['tp'] / m['n']:.3f}" if m["n"] else "-"
        print(f"{o:<30}{m['img']:>6}{m['n']:>8}{p:>9}{r:>9}")
    v = d["vacias"]
    print(f"\nImagenes sin baches anotados: {v['img']} | con falsas alarmas: {v['con_fp']}")
    print("-" * 62)


if __name__ == "__main__":
    if SALIDA.exists() and "--recalcular" not in sys.argv:
        mostrar(json.loads(SALIDA.read_text(encoding="utf-8")))
    else:
        mostrar(calcular())
