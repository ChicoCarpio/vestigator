"""Entrena el localizador de QR.

  py entrenar.py preparar                      # caché de las fotos etiquetadas y bancos de matrices (una vez)
  py entrenar.py entrenar --nombre vestigator --pasos 60000 [--reanudar]
  py entrenar.py medir --nombre vestigator --conjunto prueba
"""
import argparse, io, math, subprocess, sys, time

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps

from comun import AQUI, BANCOS, CACHE, FOTOS, MODELOS, error_esquinas, etiquetas, recuperadas, ruta_cache
from datos import Muestras
from modelo import Localizador, detectar, perdida

DISPOSITIVO = 'cuda'


def preparar():
    CACHE.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in etiquetas():
        if ruta_cache(f).exists():
            continue
        with Image.open(FOTOS / f['archivo']) as im:
            ImageOps.exif_transpose(im).convert('L').save(ruta_cache(f), quality=95)
        n += 1
    print('caché lista; nuevas:', n)
    if not (BANCOS / 'qr.bin').exists():   # bancos de matrices: QR del motor propio de Mini Cookies y otros códigos 2D como señuelos
        raise SystemExit(f'faltan los bancos de matrices en {BANCOS}')


def a_entrada(im, lado):
    """Foto en gris -> (tensor 1x1xHxW con el lado mayor en `lado` y múltiplos de 32, escala)."""
    escala = lado / max(im.size)
    w, h = max(1, round(im.width * escala)), max(1, round(im.height * escala))
    chica = np.asarray(im.resize((w, h), Image.Resampling.BOX if escala < 1 else Image.Resampling.BILINEAR), np.float32) / 255
    lienzo = np.full(((h + 31) // 32 * 32, (w + 31) // 32 * 32), 0.5, np.float32)
    lienzo[:h, :w] = chica
    return torch.from_numpy(lienzo)[None, None], escala


def dura(im, semilla):
    """Versión degradada y fija de una foto de validación (poca resolución, desenfoque, contraste, ruido, JPEG)."""
    rng = np.random.default_rng(semilla)
    f = rng.uniform(.35, .7)
    chica = im.resize((int(im.width * f), int(im.height * f)), Image.Resampling.BOX).filter(ImageFilter.GaussianBlur(rng.uniform(.4, 1.2)))
    a = np.asarray(chica.resize(im.size, Image.Resampling.BILINEAR), np.float32)
    a = (a - a.mean()) * rng.uniform(.35, .7) + a.mean() + rng.uniform(-30, 30) + rng.standard_normal(a.shape) * rng.uniform(3, 9)
    t = io.BytesIO()
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(t, 'JPEG', quality=int(rng.integers(30, 70)))
    return Image.open(t)


@torch.no_grad()
def medir(modelo, filas, lado=640, degradar=False, umbral=0.3):
    """Con la foto entera: cuántos QR encuentra (error de esquinas < 15 % del lado), cuánto yerra y cuántos de más."""
    modelo.eval()
    total = hallados = sobran = 0
    errores = []
    for i, f in enumerate(filas):
        with Image.open(ruta_cache(f)) as im:
            im = im.convert('L')
        if degradar:
            im = dura(im, i)
        x, escala = a_entrada(im, lado)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            calor, desp = modelo(x.to(DISPOSITIVO))
        det = [q / escala for _, q in detectar(calor[0], desp[0], umbral)]
        usados = set()
        for c in f['codigos']:
            total += c['comprobado']
            mejor = min(((error_esquinas(q, c['esquinas']), k) for k, q in enumerate(det) if k not in usados), default=(9, None))
            if mejor[0] < .15:
                usados.add(mejor[1])
                if c['comprobado']:
                    hallados += 1
                    errores.append(mejor[0])
        sobran += len(det) - len(usados)
    return hallados / max(total, 1), float(np.median(errores)) if errores else 9.0, sobran, total


def entrenar(nombre, pasos, lote, lr, reanudar, procesos, cada, inicio=None, rep=0):
    carpeta = MODELOS / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    ent = etiquetas('entrenamiento') + recuperadas('entrenamiento') * rep      # rep > 0: suma las fotos difíciles recuperadas, repetidas
    val = etiquetas('validacion')
    torch.manual_seed(1)
    torch.backends.cudnn.benchmark = True
    modelo = Localizador().to(DISPOSITIVO)
    if inicio:
        modelo.load_state_dict(torch.load(MODELOS / inicio / 'mejor.pt'))      # ajuste fino de un modelo propio
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=pasos, pct_start=0.05, final_div_factor=200)
    hechos, mejor = 0, 0.0
    if reanudar and (carpeta / 'ultimo.pt').exists():
        e = torch.load(carpeta / 'ultimo.pt', weights_only=False)
        modelo.load_state_dict(e['modelo']); opt.load_state_dict(e['opt']); plan.load_state_dict(e['plan'])
        hechos, mejor = e['paso'], e['mejor']
    datos = Muestras(ent, (pasos - hechos) * lote, semilla=1000 + hechos)
    cargador = torch.utils.data.DataLoader(datos, batch_size=lote, num_workers=procesos, drop_last=True,
                                           persistent_workers=True, prefetch_factor=4, pin_memory=True)
    print(f'{sum(p.numel() for p in modelo.parameters())} parámetros · entrenamiento {len(ent)} fotos · validación {len(val)} · '
          f'pasos {hechos}->{pasos} · lote {lote}', flush=True)
    t0, suma = time.time(), np.zeros(2)
    paso = hechos
    for x, calor_o, ignorar, objetos, cuantos in cargador:
        modelo.train()
        x = x.to(DISPOSITIVO, non_blocking=True).float().div_(255).unsqueeze(1)
        calor_o, ignorar = calor_o.to(DISPOSITIVO, non_blocking=True), ignorar.to(DISPOSITIVO, non_blocking=True)
        objetos, cuantos = objetos.to(DISPOSITIVO, non_blocking=True), cuantos.to(DISPOSITIVO, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            calor, desp = modelo(x)
        focal, esq = perdida(calor, desp, calor_o, ignorar, objetos, cuantos)
        total = focal + 8 * esq
        if not torch.isfinite(total):
            raise SystemExit(f'pérdida no finita en el paso {paso}')
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 5.0)
        opt.step(); plan.step()
        paso += 1
        suma += [focal.item(), esq.item()]
        if paso % 500 == 0:
            print(f'paso {paso}  calor {suma[0] / 500:.3f}  esquinas {suma[1] / 500:.4f}  {(paso - hechos) / (time.time() - t0):.1f} pasos/s', flush=True)
            suma[:] = 0
        if paso % cada == 0 or paso == pasos:
            r, e, s, n = medir(modelo, val)
            rd, ed, sd, _ = medir(modelo, val, degradar=True)
            print(f'== paso {paso}  validación: halla {r * 100:.1f} % de {n} (error {e * 100:.1f} % del lado, de más {s}) · '
                  f'degradadas: {rd * 100:.1f} % (error {ed * 100:.1f} %, de más {sd})', flush=True)
            puntaje = r + rd - e - ed - (s + sd) / max(len(val), 1) * .2
            if puntaje > mejor:
                mejor = puntaje
                torch.save(modelo.state_dict(), carpeta / 'mejor.pt')
            torch.save({'modelo': modelo.state_dict(), 'opt': opt.state_dict(), 'plan': plan.state_dict(), 'paso': paso, 'mejor': mejor},
                       carpeta / 'ultimo.tmp')
            (carpeta / 'ultimo.tmp').replace(carpeta / 'ultimo.pt')
    print('fin', flush=True)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('modo', choices=['preparar', 'entrenar', 'medir'])
    ap.add_argument('--nombre', default='vestigator')
    ap.add_argument('--pasos', type=int, default=60000)
    ap.add_argument('--lote', type=int, default=48)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--procesos', type=int, default=8)
    ap.add_argument('--cada', type=int, default=2500)
    ap.add_argument('--reanudar', action='store_true')
    ap.add_argument('--inicio', help='nombre del modelo propio del que partir (ajuste fino)')
    ap.add_argument('--rep', type=int, default=0, help='veces que se repiten las fotos recuperadas en el entrenamiento (0 = no se usan)')
    ap.add_argument('--conjunto', default='validacion')
    a = ap.parse_args()
    if a.modo == 'preparar':
        preparar()
    elif a.modo == 'entrenar':
        entrenar(a.nombre, a.pasos, a.lote, a.lr, a.reanudar, a.procesos, a.cada, a.inicio, a.rep)
    else:
        m = Localizador().to(DISPOSITIVO)
        m.load_state_dict(torch.load(MODELOS / a.nombre / 'mejor.pt'))
        for lado in (640, 960):
            for degradar in (False, True):
                r, e, s, n = medir(m, etiquetas(a.conjunto), lado, degradar)
                print(f'{a.conjunto} a {lado}{" degradadas" if degradar else ""}: halla {r * 100:.1f} % de {n}, error {e * 100:.1f} %, de más {s}')


if __name__ == '__main__':
    main()
