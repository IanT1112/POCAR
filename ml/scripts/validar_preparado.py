"""Valida ml/dataset_preparado: etiquetas, cajas y grupos entre particiones."""
import csv
import math
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "dataset_preparado"


def main():
    ti = te = tc = tv = errores = 0
    print("\nPOCAR - VALIDACION DEL DATASET PREPARADO")
    print("-" * 58)
    print(f"{'Particion':<12}{'Imagenes':>10}{'Etiquetas':>11}{'Cajas':>9}{'Vacias':>9}")
    for s in ("train", "valid", "test"):
        imgs = {p.stem for p in (BASE / s / "images").iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
        labs = list((BASE / s / "labels").glob("*.txt"))
        errores += len(imgs ^ {p.stem for p in labs})
        cajas = vacias = 0
        for p in labs:
            lineas = [x for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
            vacias += not lineas
            for x in lineas:
                try:
                    c, a, b, w, h = map(float, x.split())
                    ok = (c == 0 and all(map(math.isfinite, (a, b, w, h)))
                          and w > 0 and h > 0
                          and min(a - w / 2, b - h / 2) >= -1e-8
                          and max(a + w / 2, b + h / 2) <= 1 + 1e-8)
                except ValueError:
                    ok = False
                cajas += ok
                errores += not ok
        print(f"{s:<12}{len(imgs):>10}{len(labs):>11}{cajas:>9}{vacias:>9}")
        ti += len(imgs); te += len(labs); tc += cajas; tv += vacias
    print(f"{'TOTAL':<12}{ti:>10}{te:>11}{tc:>9}{tv:>9}")
    grupos = defaultdict(set)
    with (BASE / "particion.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            grupos[r["grupo"]].add(r["destino"])
    print("-" * 58)
    print("Errores estructurales:", errores)
    print("Grupos de similitud:", len(grupos))
    print("Grupos repartidos entre particiones:",
          sum(len(v) > 1 for v in grupos.values()))


if __name__ == "__main__":
    main()
