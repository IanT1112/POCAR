"""Evaluacion unica del modelo elegido sobre el conjunto de prueba.

1. Elige el modelo por mAP@50:95 en validacion (sin mirar test).
2. Fija el umbral de confianza con la curva F1 de validacion.
3. Evalua test una sola vez y guarda el resultado; si ya existe, solo lo muestra.

Uso:  python ml/scripts/evaluar_test.py            (evaluacion completa)
      python ml/scripts/evaluar_test.py --solo-valid  (ensayo sin tocar test)
"""
import csv
import json
import sys
from multiprocessing import freeze_support
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
RUNS = RAIZ / "ml/runs"
SALIDA = RUNS / "evaluacion_test.json"
CANDIDATOS = {"AdamW": "yolo11n_base-5", "SGD": "yolo11n_sgd"}
M95 = "metrics/mAP50-95(B)"


def elegir():
    puntajes = {}
    for nombre, carpeta in CANDIDATOS.items():
        with (RUNS / "train" / carpeta / "results.csv").open(encoding="utf-8") as f:
            filas = list(csv.DictReader(f))
        if int(filas[-1]["epoch"]) < 30:
            raise SystemExit(f"{nombre} no ha completado 30 epocas")
        puntajes[nombre] = max(float(r[M95]) for r in filas)
    return max(puntajes, key=puntajes.get)


def evaluar(modelo, split):
    return modelo.val(
        data=str(RAIZ / "ml/dataset_preparado/data.yaml"), split=split,
        imgsz=640, batch=4, workers=0, device=0, plots=True, verbose=False,
        project=str(RUNS / "eval"), name=split, exist_ok=True,
    ).box


def resumen(box, i):
    p, r = float(box.p_curve[0][i]), float(box.r_curve[0][i])
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r),
            "mAP50": float(box.map50), "mAP50_95": float(box.map)}


def mostrar(d):
    print("\nPOCAR - EVALUACION FINAL SOBRE TEST")
    print("-" * 70)
    print(f"Modelo elegido en validacion : {d['modelo']}")
    print(f"Umbral fijado en validacion  : {d['umbral']:.3f}")
    print("-" * 70)
    print(f"{'Conjunto':<12}{'Precision':>11}{'Recall':>10}{'F1':>10}{'mAP@50':>11}{'mAP@50:95':>13}")
    for s in ("valid", "test"):
        if s in d:
            m = d[s]
            print(f"{s:<12}{m['precision']:>11.4f}{m['recall']:>10.4f}{m['f1']:>10.4f}"
                  f"{m['mAP50']:>11.4f}{m['mAP50_95']:>13.4f}")
    print("-" * 70)


def main():
    if SALIDA.exists():
        mostrar(json.loads(SALIDA.read_text(encoding="utf-8")))
        return
    import numpy as np
    from ultralytics import YOLO
    from ultralytics.utils.metrics import smooth

    nombre = elegir()
    modelo = YOLO(str(RUNS / "train" / CANDIDATOS[nombre] / "weights/best.pt"))
    val = evaluar(modelo, "val")
    i = int(smooth(np.asarray(val.f1_curve).mean(0), 0.1).argmax())
    d = {"modelo": f"YOLO11n + {nombre}", "umbral": float(val.px[i]),
         "valid": resumen(val, i)}
    if "--solo-valid" not in sys.argv:
        d["test"] = resumen(evaluar(modelo, "test"), i)
        SALIDA.write_text(json.dumps(d, indent=2), encoding="utf-8")
    mostrar(d)


if __name__ == "__main__":
    freeze_support()
    main()
