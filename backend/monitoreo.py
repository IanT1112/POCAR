"""Punto 10: monitoreo de POCAR.

    python backend/monitoreo.py drift      linea base y prueba de drift simulado
    python backend/monitoreo.py servicio   reporte del registro de la API
    python backend/monitoreo.py ficha      ficha de version del modelo
"""
import hashlib
import json
import random
import sqlite3
import statistics
import sys
from contextlib import closing
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
MODELO = RAIZ / "backend/models/pocar_v1.pt"
RESULTADO = RAIZ / "backend/monitoreo_drift.json"
VARIABLES = ("brillo", "contraste", "nitidez", "confianza")
ALERTA = 0.2


def psi(base, actual, bins=5):
    import numpy as np
    cortes = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
    cortes[0], cortes[-1] = -np.inf, np.inf
    b = np.clip(np.histogram(base, cortes)[0] / len(base), 1e-4, None)
    a = np.clip(np.histogram(actual, cortes)[0] / len(actual), 1e-4, None)
    return float(np.sum((a - b) * np.log(a / b)))


def medir_lote(modelo, rutas, transformar=None):
    from PIL import Image
    from backend.estadisticas import medir
    d = {v: [] for v in VARIABLES}
    vacias = 0
    for p in rutas:
        img = Image.open(p).convert("RGB")
        if transformar:
            img = transformar(img)
        b, c, n = medir(img)
        d["brillo"].append(b)
        d["contraste"].append(c)
        d["nitidez"].append(n)
        conf = modelo.predict(img, imgsz=640, conf=0.324, verbose=False)[0].boxes.conf.tolist()
        if conf:
            d["confianza"].append(statistics.mean(conf))
        else:
            vacias += 1
    return d, vacias / len(rutas)


def drift():
    if not RESULTADO.exists():
        from PIL import ImageEnhance, ImageFilter
        from ultralytics import YOLO
        modelo = YOLO(str(MODELO))
        rutas = sorted((RAIZ / "ml/dataset_preparado/valid/images").glob("*.jpg"))
        random.Random(42).shuffle(rutas)
        mitad = len(rutas) // 2
        base, vac = medir_lote(modelo, rutas[:mitad])
        res = {"imagenes": mitad,
               "base": {v: [statistics.mean(x), statistics.stdev(x)] for v, x in base.items()},
               "base_vacias": vac, "ventanas": {}}
        ventanas = {
            "Sin cambios (control)": None,
            "Oscura al 40%": lambda i: ImageEnhance.Brightness(i).enhance(0.4),
            "Desenfocada": lambda i: i.filter(ImageFilter.GaussianBlur(2)),
            "Bajo contraste": lambda i: ImageEnhance.Contrast(i).enhance(0.4),
        }
        for nombre, t in ventanas.items():
            d, v = medir_lote(modelo, rutas[mitad:], t)
            res["ventanas"][nombre] = {"psi": {k: psi(base[k], d[k]) for k in VARIABLES},
                                       "vacias": v}
        RESULTADO.write_text(json.dumps(res, indent=2), encoding="utf-8")
    res = json.loads(RESULTADO.read_text(encoding="utf-8"))

    print(f"\nPOCAR - LINEA BASE DE MONITOREO ({res['imagenes']} imagenes de validacion)")
    print("-" * 78)
    for v, (m, s) in res["base"].items():
        print(f"{v:<12} media {m:>9.2f}   desviacion {s:>9.2f}")
    print(f"{'sin deteccion':<13}{res['base_vacias']:>14.1%}")
    print(f"\nPOCAR - PRUEBA DE DRIFT SIMULADO (PSI, alerta si > {ALERTA})")
    print("-" * 78)
    print(f"{'Ventana':<23}" + "".join(f"{v:>11}" for v in VARIABLES) + f"{'sin det.':>10}  {'Estado'}")
    for n, w in res["ventanas"].items():
        estado = "ALERTA" if max(w["psi"].values()) > ALERTA else "normal"
        print(f"{n:<23}" + "".join(f"{w['psi'][v]:>11.2f}" for v in VARIABLES)
              + f"{w['vacias']:>10.1%}  {estado}")
    print("-" * 78)


def servicio():
    with closing(sqlite3.connect(RAIZ / "backend/pocar.db")) as con:
        filas = con.execute("SELECT tiempo_ms, detecciones, confianza_media FROM predicciones").fetchall()
        val = con.execute("SELECT valoracion, COUNT(*) FROM retroalimentacion GROUP BY 1").fetchall()
    print("\nPOCAR - REPORTE DEL SERVICIO")
    print("-" * 50)
    print("Predicciones registradas :", len(filas))
    if filas:
        t = sorted(f[0] for f in filas)
        print(f"Inferencia mediana       : {statistics.median(t):.1f} ms")
        print(f"Inferencia p95           : {t[int(len(t) * 0.95) - 1]:.1f} ms")
        print(f"Sin detecciones          : {sum(f[1] == 0 for f in filas) / len(filas):.1%}")
        c = [f[2] for f in filas if f[2] is not None]
        if c:
            print(f"Confianza media          : {statistics.mean(c):.3f}")
    print("Retroalimentacion        :", ", ".join(f"{v}={n}" for v, n in val) or "ninguna")
    print("-" * 50)


def ficha():
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    from importlib.metadata import version
    test = json.loads((RAIZ / "ml/runs/evaluacion_test.json").read_text(encoding="utf-8"))
    run = RAIZ / "ml/runs/train/yolo11n_base-5"
    d = {
        "version": "pocar_v1", "experimento": "yolo11n_base-5", "umbral": 0.324,
        "sha256_pesos": sha(MODELO), "sha256_args": sha(run / "args.yaml"),
        "sha256_data": sha(RAIZ / "ml/dataset_preparado/data.yaml"),
        "sha256_particion": sha(RAIZ / "ml/dataset_preparado/particion.csv"),
        "python": sys.version.split()[0],
        "ultralytics": version("ultralytics"), "torch": version("torch"),
        "metricas_valid": test["valid"], "metricas_test": test["test"],
    }
    (RAIZ / "backend/models/pocar_v1.json").write_text(json.dumps(d, indent=2), encoding="utf-8")
    print("\nPOCAR - FICHA DE VERSION DEL MODELO")
    print("-" * 60)
    for k, v in d.items():
        if isinstance(v, dict):
            print(f"{k:<18}: mAP@50 {v['mAP50']:.4f} | mAP@50:95 {v['mAP50_95']:.4f}")
        else:
            print(f"{k:<18}: {v[:16] + '...' if k.startswith('sha') else v}")
    print("-" * 60)


if __name__ == "__main__":
    opciones = {"drift": drift, "servicio": servicio, "ficha": ficha}
    if len(sys.argv) != 2 or sys.argv[1] not in opciones:
        raise SystemExit(__doc__)
    opciones[sys.argv[1]]()
