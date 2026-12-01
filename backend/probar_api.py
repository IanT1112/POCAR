"""Pruebas del punto 9. Requiere la API encendida en 127.0.0.1:8000.

    venv\\Scripts\\python.exe backend\\probar_api.py
"""
import io
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from PIL import Image

URL = "http://127.0.0.1:8000"
IMAGENES = sorted((Path(__file__).resolve().parents[1]
                   / "ml/dataset_preparado/valid/images").glob("*.jpg"))
fallos = 0


def revisar(nombre, ok, detalle):
    global fallos
    fallos += not ok
    print(f"{'OK   ' if ok else 'FALLO'} {nombre:<38}{detalle}")


def enviar(c, datos, nombre="a.jpg", **params):
    return c.post("/predict", files={"file": (nombre, datos)}, params=params)


def main():
    with httpx.Client(base_url=URL, timeout=120) as c:
        print("\nPOCAR - PRUEBAS FUNCIONALES DE LA API")
        print("-" * 66)
        r = c.get("/health")
        revisar("Estado del servicio", r.status_code == 200, f"HTTP {r.status_code}")
        foto = IMAGENES[0].read_bytes()
        r = enviar(c, foto)
        pid = r.json().get("id")
        revisar("Imagen valida", r.status_code == 200 and "detecciones" in r.json(),
                f"HTTP {r.status_code}, {len(r.json()['detecciones'])} deteccion(es)")
        b = io.BytesIO()
        Image.new("RGB", (640, 640), (128, 128, 128)).save(b, "JPEG")
        r = enviar(c, b.getvalue())
        revisar("Imagen sin baches (gris)", r.status_code == 200 and r.json()["detecciones"] == [],
                f"HTTP {r.status_code}, lista vacia")
        for nombre, datos, par, esp in (
                ("Archivo que no es imagen", b"hola", {}, 400),
                ("Archivo mayor de 10 MB", b"0" * (10 * 1024 * 1024 + 1), {}, 413),
                ("Umbral fuera de rango", foto, {"conf": 2}, 422)):
            r = enviar(c, datos, **par)
            revisar(nombre, r.status_code == esp, f"HTTP {r.status_code} (esperado {esp})")
        for nombre, p, v, esp in (
                ("Retroalimentacion valida", pid, "correcto", 201),
                ("Retroalimentacion valor invalido", pid, "otro", 422),
                ("Retroalimentacion sin prediccion", "xx", "correcto", 404)):
            r = c.post("/feedback", json={"prediccion": p, "valoracion": v})
            revisar(nombre, r.status_code == esp, f"HTTP {r.status_code} (esperado {esp})")
        print("-" * 66)

        fotos = [p.read_bytes() for p in IMAGENES[:50]]
        total = []
        for f in fotos:
            t = time.perf_counter()
            enviar(c, f).raise_for_status()
            total.append((time.perf_counter() - t) * 1000)
        print("\nTIEMPO DE RESPUESTA DE LA API (50 imagenes, una por una)")
        print(f"Mediana: {statistics.median(total):.1f} ms | p95: {sorted(total)[47]:.1f} ms")

    with httpx.Client(base_url=URL, timeout=120) as c:
        t = time.perf_counter()
        with ThreadPoolExecutor(10) as ex:
            codigos = list(ex.map(lambda f: enviar(c, f).status_code, fotos))
        dur = time.perf_counter() - t
    errores = sum(s != 200 for s in codigos)
    revisar("Carga: 50 envios, 10 a la vez", errores == 0,
            f"errores {errores}, {50 / dur:.1f} imagenes/s")
    print(f"Pruebas fallidas: {fallos}")


if __name__ == "__main__":
    main()
