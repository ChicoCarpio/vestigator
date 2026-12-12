"""Muestras de entrenamiento: fotos reales con sus QR, QR sintéticos pegados sobre fotos y texturas, señuelos,
cambios de escala, giro y perspectiva, y degradaciones (desenfoque, movimiento, poca resolución, mala luz,
desteñido, brillos, ruido, JPEG), que son los casos que un lector de códigos no puede leer."""
import io, math

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

from comun import CACHE, FONDOS, area, banco, dentro_del_cuadro, horario, homografia, proyectar, ruta_cache

LADO = 512          # lado de entrenamiento (la red es toda convolucional: al usarla se le da la foto a 640)
PASO = 4
MAPA = LADO // PASO
MAXIMO = 8          # QR por muestra


def perspectiva(im, destino_a_origen, tamano, relleno):
    m = destino_a_origen / destino_a_origen[2, 2]
    return im.transform(tamano, Image.Transform.PERSPECTIVE, m.ravel()[:8], Image.Resampling.BILINEAR, fillcolor=relleno)


def ruido_suave(rng, w, h, celdas):
    """Campo aleatorio suave en [0,1]."""
    chico = Image.fromarray((rng.random((celdas, celdas)) * 255).astype(np.uint8))
    return np.asarray(chico.resize((w, h), Image.Resampling.BICUBIC), np.float32) / 255


class Muestras(torch.utils.data.Dataset):
    def __init__(self, filas, cuantas, semilla=0):
        self.filas, self.cuantas, self.semilla = filas, cuantas, semilla
        self.qr = self.senuelos = self.texturas = None

    def __len__(self):
        return self.cuantas

    def cargar_bancos(self):
        if self.qr is None:
            self.qr, self.senuelos = banco('qr.bin'), banco('senuelos.bin')
            self.texturas = sorted(p for d in FONDOS for p in d.glob('*.jpg'))

    # ------------------------------------------------------------ dibujar códigos
    def parche(self, rng, matriz, px):
        """Un código impreso: devuelve (imagen L, máscara, esquinas del símbolo dentro del parche)."""
        h, w = matriz.shape
        quieta = int(rng.choice([0, 1, 2, 4], p=[.1, .2, .3, .4]))
        grande = 8
        modulos = np.repeat(np.repeat(matriz, grande, 0), grande, 1).astype(np.float32) / 255
        if rng.random() < .15:      # impresión por puntos o con módulos más finos o gruesos
            im = Image.fromarray((modulos * 255).astype(np.uint8))
            im = im.filter(ImageFilter.MaxFilter(3) if rng.random() < .5 else ImageFilter.MinFilter(3))
            modulos = np.asarray(im, np.float32) / 255
        papel = rng.uniform(150, 255)
        tinta = rng.uniform(0, max(5, papel - 55))
        if rng.random() < .03:
            papel, tinta = tinta, papel         # invertido
        H, W = (h + 2 * quieta) * grande, (w + 2 * quieta) * grande
        lienzo = np.full((H, W), papel, np.float32)
        q = quieta * grande
        lienzo[q:q + h * grande, q:q + w * grande] = tinta + (papel - tinta) * modulos
        if rng.random() < .25:      # desteñido por zonas (papel térmico)
            f = np.clip((ruido_suave(rng, W, H, int(rng.integers(3, 9))) - .45) * rng.uniform(1.2, 3), 0, .9)
            lienzo = lienzo + (papel - lienzo) * f
        im = Image.fromarray(np.clip(lienzo, 0, 255).astype(np.uint8))
        if rng.random() < .15:      # manchas, rayas o un logo encima
            d = ImageDraw.Draw(im)
            if rng.random() < .4:
                r = W * rng.uniform(.06, .14)
                d.ellipse([W / 2 - r, H / 2 - r, W / 2 + r, H / 2 + r], fill=int(rng.uniform(0, 255)))
            for _ in range(int(rng.integers(1, 4))):
                x, y = rng.uniform(0, W), rng.uniform(0, H)
                d.line([x, y, x + rng.uniform(-.3, .3) * W, y + rng.uniform(-.3, .3) * H],
                       fill=int(rng.uniform(0, 255)), width=int(rng.uniform(2, 14)))
        escala = px / grande
        im = im.resize((max(8, round(W * escala)), max(8, round(H * escala))), Image.Resampling.BOX if escala < 1 else Image.Resampling.BILINEAR)
        ex, ey = im.width / W, im.height / H
        esquinas = np.array([[q, q], [q + w * grande, q], [q + w * grande, q + h * grande], [q, q + h * grande]], float) * [ex, ey]
        return im, esquinas

    def pegar(self, rng, foto, quads, matriz, lado):
        """Pega un código de unos `lado` px en la foto, sin tapar a los que ya hay. Devuelve sus esquinas o None."""
        W, H = foto.size
        h, w = matriz.shape
        im, e = self.parche(rng, matriz, max(1.0, lado / max(w, h)))
        pw, ph = im.size
        for _ in range(12):
            cx, cy = rng.uniform(pw * .6, max(pw * .6 + 1, W - pw * .6)), rng.uniform(ph * .6, max(ph * .6 + 1, H - ph * .6))
            ang = rng.uniform(0, 2 * math.pi) if rng.random() < .3 else rng.uniform(-.3, .3)
            c, s = math.cos(ang), math.sin(ang)
            base = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], float) - [pw / 2, ph / 2]
            destino = base @ np.array([[c, s], [-s, c]]) + [cx, cy] + rng.uniform(-.09, .09, (4, 2)) * max(pw, ph)
            if not any(np.linalg.norm(destino.mean(0) - o.mean(0)) < .75 * (max(pw, ph) + np.ptp(o, axis=0).max()) for o in quads):
                break
        else:
            return None
        x0, y0 = np.floor(destino.min(0)).astype(int)
        x1, y1 = np.ceil(destino.max(0)).astype(int)
        tam = (int(x1 - x0), int(y1 - y0))
        origen = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], float)
        inversa = homografia(destino - [x0, y0], origen)
        capa = perspectiva(im, inversa, tam, 0)
        mascara = perspectiva(Image.new('L', im.size, 255), inversa, tam, 0)
        if rng.random() < .35:      # la tinta toma la textura del papel que tiene debajo
            debajo = np.asarray(foto.crop((x0, y0, x1, y1)), np.float32)
            mezcla = np.asarray(capa, np.float32) * np.clip(debajo / max(np.percentile(debajo, 80), 1), .55, 1.1)
            capa = Image.fromarray(np.clip(mezcla, 0, 255).astype(np.uint8))
        foto.paste(capa, (int(x0), int(y0)), mascara)
        return proyectar(np.linalg.inv(inversa), e) + [x0, y0]

    def escena(self, rng):
        """Una textura con una hoja, renglones y algún señuelo (para cuando no se usa una foto real)."""
        W, H = int(rng.integers(600, 1300)), int(rng.integers(600, 1600))
        ruta = self.texturas[int(rng.integers(len(self.texturas)))]
        with Image.open(ruta) as t:
            foto = t.convert('L').resize((W, H))
        d = ImageDraw.Draw(foto)
        if rng.random() < .75:
            m = rng.uniform(.02, .18)
            claro = int(rng.uniform(165, 255))
            d.rectangle([W * m, H * m, W * (1 - m), H * (1 - m)], fill=claro)
            alto = int(rng.integers(12, 34))
            for y in range(int(H * m) + alto, int(H * (1 - m)) - alto, int(alto * 1.6)):
                x = W * m + 12
                while x < W * (1 - m) - 40 and rng.random() < .93:
                    ancho = rng.uniform(8, 90)
                    for k in range(int(ancho // 7)):     # «letras»
                        d.rectangle([x + k * 7, y, x + k * 7 + rng.uniform(2, 5), y + rng.uniform(.4, .8) * alto], fill=int(rng.uniform(0, 90)))
                    x += ancho + rng.uniform(5, 40)
        return foto

    def senuelo(self, rng, foto, quads):
        clase = rng.random()
        W, H = foto.size
        lado = rng.uniform(.06, .3) * max(W, H)
        if clase < .6:
            matriz = self.senuelos[int(rng.integers(len(self.senuelos)))]
        elif clase < .8:        # cuadros al azar, sin patrones de búsqueda
            n = int(rng.integers(15, 45))
            matriz = ((rng.random((n, n)) < .5) * 255).astype(np.uint8)
        else:                   # barras
            n = int(rng.integers(30, 90))
            matriz = np.repeat(((rng.random((1, n)) < .5) * 255).astype(np.uint8), max(8, n // 4), 0)
        self.pegar(rng, foto, quads, matriz, lado)

    # ------------------------------------------------------------ una muestra
    def __getitem__(self, i):
        self.cargar_bancos()
        rng = np.random.default_rng((self.semilla, i))
        tipo = rng.random()
        quads, dudosos = [], []
        if tipo < .90:
            f = self.filas[int(rng.integers(len(self.filas)))]
            with Image.open(ruta_cache(f)) as im:
                foto = im.convert('L')
            for c in f['codigos']:
                (quads if c['comprobado'] else dudosos).append(np.array(c['esquinas'], float))
            pegados = 0 if tipo < .50 else int(rng.choice([1, 2, 3], p=[.75, .18, .07]))
        else:
            foto = self.escena(rng)
            pegados = 0 if tipo > .97 else int(rng.choice([1, 2, 3], p=[.7, .2, .1]))
        reales = len(quads)
        for _ in range(pegados):
            lado = math.exp(rng.uniform(math.log(.04), math.log(.35))) * max(foto.size)
            e = self.pegar(rng, foto, quads + dudosos, self.qr[int(rng.integers(len(self.qr)))], lado)
            if e is not None:
                quads.append(e)
        if rng.random() < .18:
            self.senuelo(rng, foto, quads + dudosos)

        # --- encuadre: la foto entera, o acercada a un QR (de 22 a 380 px de lado en la muestra) ---
        W, H = foto.size
        if quads and rng.random() < .65:
            # entre los reales y los pegados, más seguido los pegados (son los degradados)
            k = int(rng.integers(reales, len(quads))) if len(quads) > reales and rng.random() < .65 else int(rng.integers(len(quads)))
            lado = np.mean(np.linalg.norm(quads[k] - np.roll(quads[k], 1, 0), axis=1))
            escala = math.exp(rng.uniform(math.log(22), math.log(380))) / lado
            foco = quads[k].mean(0)
            lugar = rng.uniform(.18, .82, 2) * LADO
        else:
            escala = LADO / max(W, H) * rng.uniform(.75, 1.35)
            foco = np.array([W / 2, H / 2])
            lugar = LADO / 2 + rng.uniform(-.08, .08, 2) * LADO
        previa = 1.0
        if escala < .7:          # achicar antes (con promedio) para que el giro no produzca dientes
            previa = min(1.0, escala * 1.3)
            foto = foto.resize((max(2, round(W * previa)), max(2, round(H * previa))), Image.Resampling.BOX)
        r = rng.random()
        ang = rng.uniform(0, 2 * math.pi) if r < .2 else math.radians(rng.uniform(-18, 18) + 90 * rng.integers(4) * (rng.random() < .25)) if r < .8 else 0.0
        c, s = math.cos(ang), math.sin(ang)
        base = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * 200
        mov = (base * (escala / previa)) @ np.array([[c, s], [-s, c]]) + lugar
        if rng.random() < .6:
            mov = mov + rng.uniform(-.11, .11, (4, 2)) * 200 * escala / previa
        a_muestra = homografia(base + foco * previa, mov)        # foto (ya achicada) -> muestra
        relleno = int(rng.uniform(0, 255))
        salida = perspectiva(foto, np.linalg.inv(a_muestra), (LADO, LADO), relleno)
        mover = lambda q: proyectar(a_muestra, q * previa)
        quads = [mover(q) for q in quads]
        dudosos = [mover(q) for q in dudosos]
        if rng.random() < .35:
            salida = salida.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            quads = [np.c_[LADO - q[:, 0], q[:, 1]] for q in quads]
            dudosos = [np.c_[LADO - q[:, 0], q[:, 1]] for q in dudosos]
        salida = self.degradar(rng, salida)
        return (torch.from_numpy(np.asarray(salida, np.uint8).copy()), *self.objetivos(quads, dudosos))

    def degradar(self, rng, im):
        if rng.random() < .3:
            f = rng.uniform(.4, .9)
            im = im.resize((int(LADO * f),) * 2, Image.Resampling.BILINEAR).resize((LADO,) * 2, Image.Resampling.BILINEAR)
        if rng.random() < .3:
            im = im.filter(ImageFilter.GaussianBlur(rng.uniform(.3, 2.0)))
        a = np.asarray(im, np.float32)
        if rng.random() < .12:      # foto movida
            n, ang = int(rng.integers(3, 10)), rng.uniform(0, math.pi)
            suma = np.zeros_like(a)
            for k in range(n):
                t = k - (n - 1) / 2
                suma += np.roll(a, (round(t * math.sin(ang)), round(t * math.cos(ang))), (0, 1))
            a = suma / n
        if rng.random() < .7:
            a = 255 * np.power(np.clip(a / 255, 0, 1), math.exp(rng.uniform(-.6, .6)))
            media = a.mean()
            a = (a - media) * rng.uniform(.4, 1.3) + media + rng.uniform(-35, 35)
        if rng.random() < .3:       # sombra o luz despareja
            a = a * (1 + (ruido_suave(rng, LADO, LADO, int(rng.integers(2, 6))) - .5) * rng.uniform(.3, 1.1))
        if rng.random() < .12:      # brillo
            x, y = rng.uniform(0, LADO, 2)
            r = rng.uniform(25, 170)
            yy, xx = np.ogrid[:LADO, :LADO]
            a = a + rng.uniform(60, 220) * np.exp(-(((xx - x) ** 2 + (yy - y) ** 2) / (r * r)).astype(np.float32))
        if rng.random() < .4:
            a = a + rng.standard_normal((LADO, LADO), dtype=np.float32) * rng.uniform(2, 14)
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        if rng.random() < .35:
            tampon = io.BytesIO()
            im.save(tampon, 'JPEG', quality=int(rng.integers(22, 90)))
            im = Image.open(tampon)
        return im

    def objetivos(self, quads, dudosos):
        calor = np.zeros((MAPA, MAPA), np.float32)
        ignorar = Image.new('L', (MAPA, MAPA), 0)
        objetos = np.zeros((MAXIMO, 10), np.float32)       # celda y, celda x, 8 coordenadas (en celdas)
        n = 0
        for q, seguro in [(q, True) for q in quads] + [(q, False) for q in dudosos]:
            parte = dentro_del_cuadro(q, LADO, LADO)
            centro = q.mean(0) / PASO
            lado = math.sqrt(max(area(q), 1)) / PASO
            if parte < .05 or lado < 2.5:
                if parte >= .05:
                    ImageDraw.Draw(ignorar).polygon([tuple(p) for p in q / PASO], fill=1)
                continue
            cx, cy = int(math.floor(centro[0])), int(math.floor(centro[1]))
            if not seguro or parte < .6 or not (0 <= cx < MAPA and 0 <= cy < MAPA) or n >= MAXIMO:
                ImageDraw.Draw(ignorar).polygon([tuple(p) for p in q / PASO], fill=1)
                continue
            sigma = max(.8, lado / 9)
            r = int(3 * sigma) + 1
            ys, xs = np.mgrid[max(0, cy - r):min(MAPA, cy + r + 1), max(0, cx - r):min(MAPA, cx + r + 1)]
            g = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))
            calor[ys, xs] = np.maximum(calor[ys, xs], g)
            objetos[n] = [cy, cx, *(horario(q) / PASO).ravel()]
            n += 1
        return torch.from_numpy(calor), torch.from_numpy(np.asarray(ignorar, np.float32).copy()), torch.from_numpy(objetos), n
