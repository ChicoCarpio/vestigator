"""Rutas, caché y geometría compartidas.

Los datos de entrenamiento (fotos, caché, etiquetas, bancos de QR generados y modelos) no forman parte de este
repositorio: las fotos son privadas. Se buscan en la carpeta que indique la variable de entorno VESTIGATOR_DATOS
(por defecto, `datos/` junto a este repositorio).
"""
import json, os
from pathlib import Path

import numpy as np

from esquinas import homografia, proyectar          # noqa: F401  (geometría ya probada)

AQUI = Path(__file__).resolve().parent
PRIV = Path(os.environ.get('VESTIGATOR_DATOS', AQUI.parent / 'datos'))
FOTOS = PRIV / 'fotos'
FONDOS = [PRIV / 'fondos']
CACHE = PRIV / 'cache'
BANCOS = PRIV / 'bancos'          # qr.bin y senuelos.bin: códigos generados con el motor propio de QR de Mini Cookies
MODELOS = PRIV / 'modelos'


def etiquetas(conjunto=None):
    filas = [json.loads(l) for l in (PRIV / 'etiquetas.jsonl').open(encoding='utf-8')]
    return [f for f in filas if conjunto is None or f['conjunto'] == conjunto]


def recuperadas(conjunto=None):
    """Fotos difíciles que solo se leyeron con la ayuda de las redes, con las esquinas reconstruidas. Aparte, para no
    mezclarlas con la validación de siempre."""
    ruta = PRIV / 'etiquetas-recuperadas.jsonl'
    filas = [json.loads(l) for l in ruta.open(encoding='utf-8')] if ruta.exists() else []
    return [f for f in filas if conjunto is None or f['conjunto'] == conjunto]


def ruta_cache(f):
    return CACHE / (f['sha256'][:24] + '.jpg')


def banco(nombre):
    datos = (BANCOS / nombre).read_bytes()
    i, salida = 0, []
    while i < len(datos):
        w, h = int.from_bytes(datos[i:i + 2], 'little'), int.from_bytes(datos[i + 2:i + 4], 'little')
        salida.append(np.frombuffer(datos, np.uint8, w * h, i + 4).reshape(h, w))
        i += 4 + w * h
    return salida


def horario(p):
    """4 esquinas en sentido horario (en pantalla), empezando por la de menor x+y."""
    p = np.asarray(p, float)
    c = p.mean(0)
    p = p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    return np.roll(p, -int(np.argmin(p.sum(1))), axis=0)


def area(p):
    if len(p) < 3:
        return 0.0
    p = np.asarray(p)
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))


def dentro_del_cuadro(q, lado_w, lado_h):
    """Fracción del área del cuadrilátero que queda dentro del cuadro (Sutherland-Hodgman)."""
    poli = [tuple(x) for x in q]
    for eje, limite, signo in ((0, 0, 1), (0, lado_w, -1), (1, 0, 1), (1, lado_h, -1)):
        ent, poli = poli, []
        for j, p in enumerate(ent):
            a = ent[j - 1]
            dp, da = signo * (p[eje] - limite), signo * (a[eje] - limite)
            if dp >= 0:
                if da < 0:
                    t = da / (da - dp)
                    poli.append((a[0] + t * (p[0] - a[0]), a[1] + t * (p[1] - a[1])))
                poli.append(p)
            elif da >= 0:
                t = da / (da - dp)
                poli.append((a[0] + t * (p[0] - a[0]), a[1] + t * (p[1] - a[1])))
        if not poli:
            return 0.0
    total = area(q)
    return area(poli) / total if total else 0.0


def error_esquinas(a, b):
    """Error medio de las 4 esquinas (la menor de las 4 rotaciones), relativo al lado de b."""
    a, b = horario(a), horario(b)
    lado = np.mean(np.linalg.norm(b - np.roll(b, 1, 0), axis=1))
    return min(np.linalg.norm(np.roll(a, k, 0) - b, axis=1).mean() for k in range(4)) / max(lado, 1e-6)
