"""POCAR - demo publica en Streamlit.

Local: streamlit run streamlit_app/app.py
"""
import io
import time
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

from detector import Detector

AQUI = Path(__file__).resolve().parent
UMBRAL = 0.324  # fijado en validacion
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELES = 40_000_000

st.set_page_config(page_title="POCAR - Detector de baches", page_icon="🛣️", layout="wide")


@st.cache_resource(show_spinner="Cargando el modelo…")
def cargar_modelo():
    return Detector(AQUI / "pocar_v1.onnx")


def abrir(datos):
    if len(datos) > MAX_BYTES:
        raise ValueError("La imagen supera 10 MB.")
    try:
        img = Image.open(io.BytesIO(datos))
        grande = img.width * img.height > MAX_PIXELES
        if not grande:
            img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception:
        raise ValueError("El archivo no es una imagen válida.") from None
    if grande:
        raise ValueError("La imagen tiene demasiados píxeles.")
    if min(img.size) < 32:
        raise ValueError("La imagen es demasiado pequeña.")
    return img


def dibujar(img, detecciones):
    img = img.copy()
    d = ImageDraw.Draw(img)
    e = max(img.size) / 640
    fuente = ImageFont.load_default(size=max(10, round(15 * e)))
    for conf, caja in detecciones:
        d.rectangle(caja, outline="#f2b705", width=max(1, round(3 * e)))
        texto = f"bache {conf:.2f}"
        y = max(0, caja[1] - 20 * e)
        fondo = d.textbbox((caja[0] + 4 * e, y), texto, font=fuente)
        d.rectangle([caja[0], fondo[1] - 2 * e, fondo[2] + 4 * e, fondo[3] + 2 * e], fill="#f2b705")
        d.text((caja[0] + 4 * e, y), texto, fill="#1c2126", font=fuente)
    return img


st.title("POCAR")
st.write("Detección de baches en imágenes de vías")

with st.sidebar:
    archivo = st.file_uploader("Imagen de la vía", type=["jpg", "jpeg", "png"],
                               help="JPG o PNG de hasta 10 MB")
    ejemplo = st.checkbox("Usar imagen de ejemplo", disabled=archivo is not None)
    conf = st.slider("Confianza mínima", 0.05, 0.95, UMBRAL, 0.001, format="%.3f")
    st.caption("Al subir una foto, se procesa en el servidor donde está publicada la app. "
               "La aplicación no la guarda en disco. No subas imágenes con rostros o placas "
               "legibles.")
    st.caption("Proyecto académico. Modelo YOLO11n (Ultralytics, AGPL-3.0). "
               "[Código fuente](https://github.com/IanT1112/POCAR)")

if archivo is not None:
    datos = archivo.getvalue()
elif ejemplo:
    datos = (AQUI / "ejemplo.jpg").read_bytes()
else:
    st.info("Sube una imagen o marca **Usar imagen de ejemplo** para comenzar.")
    st.stop()

try:
    imagen = abrir(datos)
except ValueError as e:
    st.error(str(e))
    st.stop()

t = time.perf_counter()
detecciones = cargar_modelo().predecir(np.asarray(imagen), conf)
ms = (time.perf_counter() - t) * 1000

n = len(detecciones)
st.subheader("1 bache detectado" if n == 1 else f"{n} baches detectados")
st.caption(f"Modelo pocar_v1 · {imagen.width} × {imagen.height} px · {ms:.0f} ms")
st.image(dibujar(imagen, detecciones))
if detecciones:
    st.dataframe(
        [{"Bache": i, "Confianza": round(c, 3), "x1": round(b[0]), "y1": round(b[1]),
          "x2": round(b[2]), "y2": round(b[3])}
         for i, (c, b) in enumerate(detecciones, 1)], hide_index=True)
st.warning("Herramienta de apoyo. Que no aparezca una detección no significa que no haya baches.")
