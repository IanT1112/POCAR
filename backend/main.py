"""POCAR - API de deteccion de baches.

Ejecutar desde la raiz del proyecto:
    venv\\Scripts\\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

No se guardan las imagenes recibidas: solo su hash SHA-256 y estadisticas.
"""
import hashlib
import io
import os
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from ultralytics import YOLO

from backend.estadisticas import medir

RAIZ = Path(__file__).resolve().parents[1]
MODELO = Path(os.getenv("POCAR_MODELO", RAIZ / "backend/models/pocar_v1.pt"))
BD = Path(os.getenv("POCAR_BD", RAIZ / "backend/pocar.db"))
VERSION = "pocar_v1 (yolo11n_base-5)"
UMBRAL = 0.324  # fijado en validacion
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELES = 40_000_000

app = FastAPI(title="POCAR - Detector de baches", version="1.0")
modelo = YOLO(str(MODELO))
candado = threading.Lock()  # el modelo atiende una inferencia a la vez


def conectar():
    con = sqlite3.connect(BD, timeout=10)
    con.execute("PRAGMA foreign_keys = ON")
    return con


with closing(conectar()) as con, con:
    con.execute("""CREATE TABLE IF NOT EXISTS predicciones(
        id TEXT PRIMARY KEY, fecha TEXT DEFAULT CURRENT_TIMESTAMP, modelo TEXT,
        hash_imagen TEXT, ancho INT, alto INT, umbral REAL, detecciones INT,
        confianza_media REAL, brillo REAL, contraste REAL, tiempo_ms REAL, nitidez REAL)""")
    if "nitidez" not in {c[1] for c in con.execute("PRAGMA table_info(predicciones)")}:
        con.execute("ALTER TABLE predicciones ADD COLUMN nitidez REAL")
    con.execute("""CREATE TABLE IF NOT EXISTS retroalimentacion(
        id INTEGER PRIMARY KEY, fecha TEXT DEFAULT CURRENT_TIMESTAMP,
        prediccion TEXT REFERENCES predicciones(id), valoracion TEXT, comentario TEXT)""")


class Retroalimentacion(BaseModel):
    prediccion: str
    valoracion: Literal["correcto", "falso_positivo", "bache_omitido"]
    comentario: str = Field("", max_length=500)


@app.get("/", include_in_schema=False)
def pagina():
    return FileResponse(RAIZ / "web/index.html")


@app.get("/health")
def health():
    return {"estado": "ok", "modelo": VERSION, "umbral": UMBRAL}


@app.post("/predict")
def predict(file: UploadFile = File(...),
            conf: float = Query(UMBRAL, ge=0.05, le=0.95)):
    datos = file.file.read(MAX_BYTES + 1)
    if len(datos) > MAX_BYTES:
        raise HTTPException(413, "La imagen supera 10 MB")
    try:
        img = Image.open(io.BytesIO(datos))
        if img.width * img.height > MAX_PIXELES:
            raise HTTPException(413, "La imagen tiene demasiados pixeles")
        img = ImageOps.exif_transpose(img).convert("RGB")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "El archivo no es una imagen valida")

    with candado:
        t0 = time.perf_counter()
        r = modelo.predict(img, imgsz=640, conf=conf, verbose=False)[0]
        confs, cajas = r.boxes.conf.tolist(), r.boxes.xyxy.tolist()
        ms = (time.perf_counter() - t0) * 1000

    brillo, contraste, nitidez = medir(img)
    pid = uuid.uuid4().hex
    with closing(conectar()) as con, con:
        con.execute(
            "INSERT INTO predicciones(id, modelo, hash_imagen, ancho, alto, umbral, detecciones,"
            " confianza_media, brillo, contraste, tiempo_ms, nitidez) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (pid, VERSION, hashlib.sha256(datos).hexdigest(), img.width, img.height, conf,
             len(confs), sum(confs) / len(confs) if confs else None,
             brillo, contraste, ms, nitidez))
    return {
        "id": pid, "modelo": VERSION, "umbral": conf,
        "ancho": img.width, "alto": img.height, "tiempo_ms": round(ms, 1),
        "detecciones": [
            {"clase": "pothole", "confianza": round(c, 4), "bbox_xyxy": [round(v, 1) for v in b]}
            for c, b in zip(confs, cajas)],
    }


@app.post("/feedback", status_code=201)
def feedback(r: Retroalimentacion):
    try:
        with closing(conectar()) as con, con:
            con.execute(
                "INSERT INTO retroalimentacion(prediccion, valoracion, comentario) VALUES (?,?,?)",
                (r.prediccion, r.valoracion, r.comentario))
    except sqlite3.IntegrityError:
        raise HTTPException(404, "La prediccion no existe")
    return {"estado": "registrado"}
