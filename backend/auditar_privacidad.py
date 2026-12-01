"""Punto 11: que datos guarda POCAR y que metadatos traen las imagenes."""
import sqlite3
from contextlib import closing
from pathlib import Path

from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
BD = RAIZ / "backend/pocar.db"


def main():
    print("\nPOCAR - AUDITORIA DE PRIVACIDAD")
    print("-" * 70)
    with closing(sqlite3.connect(f"file:{BD.as_posix()}?mode=ro", uri=True)) as con:
        blobs = 0
        for tabla in ("predicciones", "retroalimentacion"):
            cols = [c[1] for c in con.execute(f"PRAGMA table_info({tabla})")]
            print(f"Tabla {tabla}:")
            for i in range(0, len(cols), 6):
                print("   " + ", ".join(cols[i:i + 6]))
            for c in cols:
                blobs += con.execute(
                    f"SELECT COUNT(*) FROM {tabla} WHERE typeof({c}) = 'blob'").fetchone()[0]
    print("Contenido binario (imagenes) en la base de datos:", blobs)

    total = exif = gps = 0
    for p in (RAIZ / "ml/dataset_preparado").glob("*/images/*"):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            with Image.open(p) as im:
                e = im.getexif()
                total += 1
                exif += bool(e)
                gps += bool(e.get_ifd(0x8825))
    print(f"Imagenes del dataset: {total} | con metadatos EXIF: {exif} | con GPS: {gps}")

    codigo = (RAIZ / "backend/main.py").read_text(encoding="utf-8")
    guarda = any(x in codigo for x in (".save(", "write_bytes", 'open(datos', "copyfileobj"))
    print("La API contiene instrucciones para guardar imagenes:", "SI" if guarda else "NO")
    print("-" * 70)


if __name__ == "__main__":
    main()
