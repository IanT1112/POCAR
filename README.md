# POCAR - Detector de baches

Prototipo académico que localiza baches en imágenes de vías con YOLO11n.
Es una herramienta de apoyo: que no haya detecciones no garantiza que no haya baches.

## Estructura

| Carpeta | Contenido |
|---|---|
| `ml/scripts/` | Limpieza, partición, entrenamiento, evaluación y explicabilidad |
| `ml/dataset_preparado/` | Dataset final y `particion.csv` |
| `backend/` | API, modelo `pocar_v1.pt`, pruebas y monitoreo |
| `web/` | Interfaz web |

## Instalación (Windows, Python 3.12)

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

## Uso

1. Encender el servicio desde la carpeta del proyecto:

   ```powershell
   .\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```

2. Abrir <http://127.0.0.1:8000>.
3. Elegir una imagen de hasta 10 MB y pulsar **Detectar baches**.
4. Revisar las cajas y, si se desea, ajustar la confianza mínima y repetir.
5. Valorar el resultado con los botones.
6. Apagar el servicio con `Ctrl + C`.

| Problema | Solución |
|---|---|
| La página no abre | Comprobar que la terminal muestra "Uvicorn running" |
| El puerto 8000 está ocupado | Cerrar el otro servicio o usar `--port 8001` |
| "El archivo no es una imagen valida" | Usar JPG o PNG |
| "La imagen supera 10 MB" | Reducir la imagen |

## Reproducción

| Script | Función |
|---|---|
| `ml/scripts/validar_preparado.py` | Verifica el dataset final |
| `ml/scripts/entrenar_modelo.py` | Entrena con AdamW |
| `ml/scripts/entrenar_sgd.py` | Entrena con SGD |
| `ml/scripts/comparar_optimizadores.py` | Compara ambos |
| `ml/scripts/evaluar_test.py` | Muestra la evaluación final guardada |
| `ml/scripts/analizar_sesgos.py` | Sensibilidad y sesgos |
| `ml/scripts/explicar_modelo.py` | Mapas de oclusión |
| `backend/probar_api.py` | Pruebas de la API (debe estar encendida) |
| `backend/monitoreo.py` | Drift, reporte del servicio y ficha de versión |

Los entrenamientos (`ml/runs/`) no se versionan: en un clon nuevo deben generarse.
`ml/dataset_preparado/data.yaml` contiene una ruta absoluta; debe ajustarse en otro equipo.

## Pendiente

Validación cruzada GroupKFold, validación de campo y construcción del contenedor Docker.

## Licencias

Dataset: MIT según los archivos descargados de Roboflow. Ultralytics YOLO11: AGPL-3.0.

## Demo en Streamlit

Local (en un entorno virtual aparte): `pip install -r streamlit_app/requirements.txt` y
`streamlit run streamlit_app/app.py`.

Streamlit Community Cloud: archivo principal `streamlit_app/app.py`, Python 3.12.
Usa `streamlit_app/pocar_v1.onnx`, exportado de `backend/models/pocar_v1.pt`; la
equivalencia se comprueba con `ml/scripts/verificar_onnx.py`.
