"""Red del localizador de QR: MobileNetV3-Small desde cero (sin pesos de terceros), en gris, con un decodificador
pequeño. Salidas a un cuarto de resolución: un mapa de calor del centro de cada QR y, en cada celda, los 8
desplazamientos hasta sus 4 esquinas."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from comun import horario

PASO = 4
ESCALA_DESP = 16.0      # la red predice desplazamientos / 16 celdas


class Localizador(nn.Module):
    def __init__(self, ancho=64):
        super().__init__()
        f = torchvision.models.mobilenet_v3_small(weights=None).features
        f[0][0] = nn.Conv2d(1, 16, 3, 2, 1, bias=False)
        self.b = nn.ModuleList([f[0:2], f[2:4], f[4:9], f[9:12]])       # pasos 4, 8, 16, 32
        self.lat = nn.ModuleList([nn.Conv2d(c, ancho, 1) for c in (16, 24, 48, 96)])
        self.suave = nn.ModuleList([nn.Sequential(nn.Conv2d(ancho, ancho, 3, 1, 1, groups=ancho, bias=False),
                                                  nn.Conv2d(ancho, ancho, 1, bias=False), nn.BatchNorm2d(ancho),
                                                  nn.Hardswish()) for _ in range(3)])

        def cabeza(canales):
            return nn.Sequential(nn.Conv2d(ancho, ancho, 3, 1, 1, bias=False), nn.BatchNorm2d(ancho), nn.Hardswish(),
                                 nn.Conv2d(ancho, canales, 1))
        self.calor, self.desp = cabeza(1), cabeza(8)
        nn.init.constant_(self.calor[-1].bias, -4.6)

    def forward(self, x):
        """x: (B,1,H,W) en [0,1]. Devuelve (calor sin sigmoide (B,1,H/4,W/4), desplazamientos (B,8,H/4,W/4))."""
        x = (x - 0.5) / 0.25
        fs = []
        for bloque in self.b:
            x = bloque(x)
            fs.append(x)
        y = self.lat[3](fs[3])
        for k in (2, 1, 0):
            y = self.suave[k](F.interpolate(y, size=fs[k].shape[-2:], mode='bilinear', align_corners=False) + self.lat[k](fs[k]))
        return self.calor(y), self.desp(y)


def perdida(calor, desp, objetivo, ignorar, objetos, cuantos):
    calor, desp = calor.float()[:, 0], desp.float()
    B, H, W = calor.shape
    p = calor.sigmoid().clamp(1e-5, 1 - 1e-5)
    centro = objetivo.ge(0.999).float()
    cerca = (1 - objetivo).pow(4)
    focal = -(centro * (1 - p).pow(2) * p.log() + (1 - centro) * (1 - ignorar) * cerca * p.pow(2) * (1 - p).log())
    focal = focal.sum() / centro.sum().clamp_min(1)
    # esquinas: en la celda del centro y sus 8 vecinas; vale la mejor de las 4 rotaciones del orden
    validos = torch.arange(objetos.shape[1], device=calor.device)[None] < cuantos[:, None]
    b, k = validos.nonzero(as_tuple=True)
    if not len(b):
        return focal, desp.sum() * 0
    o = objetos[b, k]
    cy, cx, q = o[:, 0].long(), o[:, 1].long(), o[:, 2:].reshape(-1, 4, 2)
    vecinas = torch.tensor([(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], device=calor.device)
    y = (cy[:, None] + vecinas[:, 0]).clamp(0, H - 1)
    x = (cx[:, None] + vecinas[:, 1]).clamp(0, W - 1)
    pred = desp[b[:, None], :, y, x] * ESCALA_DESP                      # (N,9,8)
    pred = pred.reshape(len(b), 9, 4, 2) + torch.stack([x + 0.5, y + 0.5], -1)[:, :, None]
    giros = torch.stack([q.roll(s, 1) for s in range(4)], 1)            # (N,4,4,2)
    error = F.smooth_l1_loss(pred[:, :, None].expand(-1, -1, 4, -1, -1), giros[:, None].expand(-1, 9, -1, -1, -1),
                             reduction='none', beta=0.5).sum(-1).mean(-1).min(-1).values       # (N,9)
    lado = (q - q.roll(1, 1)).norm(dim=-1).mean(-1).clamp_min(4)
    peso = torch.where((vecinas == 0).all(1), 1.0, 0.4)
    esquinas = ((error * peso).sum(1) / peso.sum() / lado).mean()
    return focal, esquinas


@torch.no_grad()
def detectar(calor, desp, umbral=0.25, maximo=8):
    """De las salidas de UNA imagen a una lista de (puntaje, esquinas en píxeles de la entrada de la red)."""
    p = calor.float().sigmoid()[None] if calor.dim() == 3 else calor.float().sigmoid()
    picos = p * (F.max_pool2d(p, 5, 1, 2) == p)
    _, _, H, W = p.shape
    valores, indices = picos.flatten().topk(min(maximo, H * W))
    salida = []
    desp = desp.float().reshape(8, H, W)
    for v, i in zip(valores.tolist(), indices.tolist()):
        if v < umbral:
            break
        y, x = divmod(i, W)
        d = desp[:, y, x].cpu().numpy().reshape(4, 2) * ESCALA_DESP + [x + 0.5, y + 0.5]
        q = horario(d * PASO)
        centro = q.mean(0)
        if any(np.linalg.norm(centro - o.mean(0)) < 0.35 * np.ptp(o, axis=0).max() for _, o in salida):
            continue
        salida.append((v, q))
    return salida
