"""Geometría de las etiquetas: las 4 esquinas de un QR (arriba izq., arriba der., abajo der.,
abajo izq. del propio símbolo) y el recorte enderezado para comprobarlas."""
import numpy as np
from PIL import Image


def homografia(origen, destino):
    """Matriz 3x3 que lleva 4 puntos de origen a 4 de destino."""
    filas, valores = [], []
    for (x, y), (u, v) in zip(origen, destino):
        filas += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        valores += [u, v]
    return np.append(np.linalg.solve(np.array(filas, float), np.array(valores, float)), 1).reshape(3, 3)


def proyectar(m, puntos):
    p = np.c_[np.array(puntos, float), np.ones(len(puntos))] @ m.T
    return p[:, :2] / p[:, 2:]


def de_puntos_del_lector(puntos, tamano):
    """Esquinas a partir de los puntos que da un lector de QR: patrones de búsqueda (abajo izq., arriba izq.,
    arriba der.) y, desde la versión 2, el de alineación. Sin el cuarto punto se supone sin
    perspectiva. Devuelve (esquinas, con_alineacion)."""
    d = tamano
    modulos = [(3.5, d - 3.5), (3.5, 3.5), (d - 3.5, 3.5)]
    cuadro = [(0, 0), (d, 0), (d, d), (0, d)]
    if len(puntos) >= 4 and d >= 25:
        m = homografia(modulos + [(d - 6.5, d - 6.5)], puntos[:4])
        return proyectar(m, cuadro).tolist(), True
    afin = np.linalg.solve(np.c_[np.array(modulos, float), np.ones(3)], np.array(puntos[:3], float))
    return (np.c_[np.array(cuadro, float), np.ones(4)] @ afin).tolist(), False


def enderezar(imagen, esquinas, tamano, px=6, margen=4):
    """Recorta el QR y lo pone derecho: `px` píxeles por módulo y `margen` módulos alrededor."""
    lado = (tamano + 2 * margen) * px
    a, b = margen * px, (margen + tamano) * px
    m = homografia([(a, a), (b, a), (b, b), (a, b)], esquinas)      # salida -> foto
    return imagen.transform((lado, lado), Image.Transform.PERSPECTIVE, (m / m[2, 2]).ravel()[:8],
                            Image.Resampling.BILINEAR, fillcolor=255)


def error_en_modulos(a, b, tamano):
    """Mayor distancia entre esquinas correspondientes, en módulos del QR."""
    a, b = np.array(a, float), np.array(b, float)
    lado = np.mean([np.linalg.norm(a[i] - a[(i + 1) % 4]) for i in range(4)])
    return float(np.linalg.norm(a - b, axis=1).max() / (lado / tamano))
