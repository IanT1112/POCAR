"""Estadisticas de imagen compartidas por la API y el monitoreo."""
import cv2
import numpy as np


def medir(img_pil):
    """Brillo, contraste y nitidez (varianza del laplaciano) en grises."""
    g = np.asarray(img_pil.convert("L"))
    return float(g.mean()), float(g.std()), float(cv2.Laplacian(g, cv2.CV_64F).var())
