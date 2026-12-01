"""Punto 8: explicabilidad por oclusion (validacion).

Se tapa la imagen por zonas y se mide cuanto baja la confianza de una deteccion.
Rojo = zona cuya oclusion reduce mas la confianza.
Las detecciones se eligen al azar (semilla 42): 3 aciertos y 3 falsas alarmas.
"""
import random

import cv2
import numpy as np
from ultralytics import YOLO

from analizar_sesgos import IOU, PESOS, RAIZ, UMBRAL, cargar, iou

SALIDA = RAIZ / "ml/images/explicabilidad_oclusion.jpg"
PARCHE, PASO, LOTE = 40, 20, 8


def mapa(modelo, im, caja, conf):
    acum = np.zeros((640, 640), np.float32)
    cuenta = np.zeros((640, 640), np.float32)
    pos = [(x, y) for y in range(-20, 640, PASO) for x in range(-20, 640, PASO)]
    for i in range(0, len(pos), LOTE):
        zonas, lote = [], []
        for x, y in pos[i:i + LOTE]:
            s = np.s_[max(y, 0):y + PARCHE, max(x, 0):x + PARCHE]
            c = im.copy()
            c[s] = 114
            zonas.append(s)
            lote.append(c)
        res = modelo.predict(lote, imgsz=640, conf=0.01, iou=0.7, device=0, verbose=False)
        for s, r in zip(zonas, res):
            q = max((k for k, b in zip(r.boxes.conf.tolist(), r.boxes.xyxyn.tolist())
                     if iou(b, caja) >= 0.3), default=0.0)
            acum[s] += max(conf - q, 0)
            cuenta[s] += 1
    return acum / np.maximum(cuenta, 1)


def main():
    modelo = YOLO(str(PESOS))
    aciertos, falsas = [], []
    for img, cajas in cargar():
        im = cv2.resize(cv2.imread(str(img)), (640, 640))
        b = modelo.predict(im, imgsz=640, conf=UMBRAL, iou=0.7, device=0,
                           verbose=False)[0].boxes
        for k, p in zip(b.conf.tolist(), b.xyxyn.tolist()):
            m = max((iou(p, c) for c in cajas), default=0)
            if m >= IOU:
                aciertos.append((img, k, p))
            elif m < 0.1:
                falsas.append((img, k, p))

    rnd = random.Random(42)
    filas = []
    print("\nPOCAR - EXPLICABILIDAD POR OCLUSION (VALIDACION)")
    for tipo, lista in (("ACIERTO", aciertos), ("FALSA ALARMA", falsas)):
        for img, k, p in rnd.sample(lista, 3):
            im = cv2.resize(cv2.imread(str(img)), (640, 640))
            m = mapa(modelo, im, p, k)
            x1, y1, x2, y2 = [int(v * 640) for v in p]
            px = max(x2 - x1, PARCHE) // 2
            py = max(y2 - y1, PARCHE) // 2
            zona = m[max(y1 - py, 0):y2 + py, max(x1 - px, 0):x2 + px]
            print(f"{tipo:<13} conf={k:.2f} | caida max={m.max():.2f} | "
                  f"efecto cerca de la caja={zona.sum() / max(m.sum(), 1e-9):.0%} "
                  f"(area {zona.size / m.size:.0%}) | {img.name[:30]}", flush=True)
            n = (m / max(m.max(), 1e-9) * 255).astype(np.uint8)
            calor = cv2.addWeighted(im, 0.5, cv2.applyColorMap(n, cv2.COLORMAP_JET), 0.5, 0)
            izq = im.copy()
            for c in (izq, calor):
                cv2.rectangle(c, (x1, y1), (x2, y2), (255, 255, 255), 2)
            cv2.rectangle(izq, (0, 0), (400, 40), (0, 0, 0), -1)
            cv2.putText(izq, f"{tipo} conf {k:.2f}", (8, 29),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            filas.append(np.hstack([izq, calor]))
    final = np.hstack([np.vstack(filas[:3]), np.vstack(filas[3:])])
    cv2.imwrite(str(SALIDA), cv2.resize(final, (1600, 1200)))
    print("Imagen guardada:", SALIDA)


if __name__ == "__main__":
    main()
