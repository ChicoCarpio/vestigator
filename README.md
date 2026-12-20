# Vestigator

**Vestigator** (latín: el que sigue el rastro) es una red neuronal propia de [Mini Cookies](https://www.minicookies.net) que encuentra los códigos QR en una foto y marca sus cuatro esquinas. No lee el código: con esas esquinas el QR se endereza y se recorta para que el lector de códigos lo lea, y si la imagen está muy estropeada, **Restitutor** (otra red propia) limpia el recorte antes.

En el sitio actúa solo en el [lector de códigos](https://www.minicookies.net/herramientas/lector-codigos) y en el paso «Leer códigos» de Flujos, cuando se elige **«Esfuerzo: Alto»**, y corre entera en el navegador: la imagen no sale de la computadora.

| Versión | Publicada | Archivo | SHA-256 |
|---|---|---|---|
| **Vestigator Phone V1** | 2026-11-28 | [`modelo/vestigator-phone-v1.onnx`](modelo/vestigator-phone-v1.onnx) (3,9 MB) | `aee28f5e02ce44aba3523aa43b9c86b6fcffcef40ccc12452cbddebda191e42d` |

## Cómo es
- **Arquitectura:** red tipo MobileNetV3-Small en grises con una FPN chica, salida cada 4 píxeles; 971.273 parámetros, entrenada desde cero, sin pesos de terceros.
- **Entrada:** `imagen` (1, 1, alto, ancho), gris 0..1, con alto y ancho múltiplos de 32 (en el sitio, el lado mayor a 640 px).
- **Salidas:** `picos` (1, 1, alto/4, ancho/4), la probabilidad de que ahí esté el centro de un QR, solo en los máximos locales; y `esquinas` (1, 8, alto/4, ancho/4), el desplazamiento hasta cada una de las 4 esquinas.
- **Entrenamiento:** 60.000 pasos (unas 3 horas en una GPU de escritorio).
- **Datos:** fotos privadas con códigos QR (no se publican), con sus esquinas comprobadas: cada QR se endereza y se vuelve a leer. A esas fotos se suman QR generados con el motor de QR propio de Mini Cookies, pegados sobre fotos y texturas CC0 de [ambientCG](https://ambientcg.com) con perspectiva y defectos simulados, y otros códigos de dos dimensiones como señuelos, para que no los confunda. La prueba se aparta antes de entrenar y un mismo contenido nunca está en dos grupos.

## Resultados
- **Localizar** (838 fotos de prueba): encuentra el 99,9 % de los QR a 640 px, con un error de esquinas del 1,5 % del lado.
- **Leer**, en fotos que el lector de códigos no leía por sí solo:

| Fotos | Vestigator solo | Vestigator + Restitutor |
|---|---|---|
| Fotos estropeadas de prueba (623) | 107 (17,2 %) | **349 (56,0 %)** |
| Fotos reales sin lectura (2.000) | 10 (0,50 %) | **18 (0,90 %)** |

- Ninguna lectura falsa en esas pruebas.
- No memoriza los códigos con que se entrenó: tapando parte del QR, acierta lo tapado igual que al azar.

## Qué hay aquí
- `modelo/vestigator-phone-v1.onnx`: el modelo publicado, con los datos de autor y la licencia dentro del archivo (`metadata_props`).
- `ia/modelo.py`: la red, la pérdida y la detección. `ia/entrenar.py`: preparación, entrenamiento y medición. `ia/datos.py`: cómo se arman las muestras y se estropean las fotos. `ia/esquinas.py` y `ia/comun.py`: geometría y rutas. `ia/exportar.py`: la exportación a ONNX y la firma.
- Las fotos de entrenamiento no se publican, así que el entrenamiento no se puede repetir tal cual con este repositorio.

## Licencia
[Licencia de Código Fuente y Modelos de Mini Cookies 1.3](LICENSE.md). El código se puede leer y estudiar; **el modelo solo se puede usar dentro de las herramientas de minicookies.net**: no se permite copiarlo para otro uso, redistribuirlo, modificarlo, reentrenarlo ni usarlo para entrenar otros modelos sin permiso escrito. Para pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

La licencia es la misma del sitio; sus menciones a `vendor/` y `creditos.html` se refieren al repositorio [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) y a los [créditos del sitio](https://www.minicookies.net/creditos). Este repositorio no incluye código de terceros: las librerías que usa (PyTorch, ONNX y otras) se instalan aparte, cada una con su licencia.

Este repositorio no acepta contribuciones: los *pull requests* se cierran sin revisarlos. Para avisar de un error o pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

© 2026 Daniels Torres Solano (Mini Cookies). Todos los derechos reservados.

---

## English
**Vestigator** is a Mini Cookies in-house neural network that finds QR codes in a photo and marks their four corners, so the code can be straightened and read; **Restitutor** cleans the crop when the image is badly damaged. On the site it runs only with **"Effort: High"**, fully inside the browser.

- MobileNetV3-Small-style network in grayscale with a small FPN, 971,273 parameters, trained from scratch on private photos (not published) and generated QR codes.
- Finds 99.9 % of the QR codes in 838 test photos (corner error 1.5 % of the side). On photos the code reader could not read: degraded test photos 17.2 % → **56.0 %** read (Vestigator alone vs. Vestigator + Restitutor); real unreadable photos 0.50 % → **0.90 %**; no false reads.
- License: [Mini Cookies Source Code and Models License 1.3](LICENSE.md) (source-available, not open source). The code may be read and studied; the model may only be used inside the tools of minicookies.net: without written permission you may not copy it for other uses, redistribute, modify or retrain it, or use it to train other models. The Spanish text of the license prevails.
- The license is the same as the site's; its references to `vendor/` and `creditos.html` point to the [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) repository and the [site credits](https://www.minicookies.net/en/creditos). This repository includes no third-party code: the libraries it uses (PyTorch, ONNX and others) are installed separately, each under its own license.
- This repository does not accept contributions: pull requests are closed without review. To report a bug or ask for a permission: [minicookies.net/contacto](https://www.minicookies.net/en/contacto).
