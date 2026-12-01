"""Reanuda el experimento SGD interrumpido en la epoca 16 desde last.pt.

Conserva los argumentos originales (args guardados en el checkpoint), incluido
el optimizador. La reanudacion no restaura el estado de los generadores
aleatorios, por lo que no equivale bit a bit a una ejecucion continua.
"""
import ctypes
import os
from multiprocessing import freeze_support
from pathlib import Path

import torch
from ultralytics import YOLO


def evitar_suspension():
    """Impide que Windows se suspenda mientras viva este proceso."""
    if os.name == "nt":
        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def main():
    raiz = Path(__file__).resolve().parents[2]
    checkpoint = raiz / "ml/runs/train/yolo11n_sgd/weights/last.pt"

    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA no disponible")

    evitar_suspension()
    print("POCAR - REANUDACION DEL EXPERIMENTO 2: SGD")
    print("Checkpoint:", checkpoint)

    YOLO(str(checkpoint)).train(resume=True)

    print("\nEXPERIMENTO SGD FINALIZADO")


if __name__ == "__main__":
    freeze_support()
    main()
