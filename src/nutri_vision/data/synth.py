"""Geração de dataset sintético de caracteres impressos de rótulos."""
import functools
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .classes import CLASSES, NUM_CLASSES

# Fontes sans-serif comuns em embalagens, disponíveis no sistema.
FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]

# Texto desenhado para cada classe (blank = vazio).
GLYPH = {c: c for c in CLASSES if c != "blank"}
GLYPH["blank"] = ""


@functools.lru_cache(maxsize=None)
def _available_fonts():
    return [p for p in FONT_PATHS if os.path.exists(p)] or [None]


def render_char(char: str, seed: int) -> np.ndarray:
    """Renderiza um caractere em imagem 28x28 uint8 (fundo claro, tinta escura) com augmentation."""
    rng = np.random.default_rng(seed)
    fonts = _available_fonts()
    canvas = 40  # renderiza maior, depois recorta/reduz
    bg = int(rng.integers(220, 256))
    img = Image.new("L", (canvas, canvas), color=bg)
    text = GLYPH[char]
    if text:
        font_path = fonts[int(rng.integers(0, len(fonts)))]
        size = int(rng.integers(24, 34))
        font = ImageFont.truetype(font_path, size) if font_path else ImageFont.load_default()
        draw = ImageDraw.Draw(img)
        bbox = draw.textbbox((0, 0), text, font=font)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x = (canvas - w) / 2 - bbox[0] + rng.integers(-2, 3)
        y = (canvas - h) / 2 - bbox[1] + rng.integers(-2, 3)
        ink = int(rng.integers(0, 60))
        draw.text((x, y), text, fill=ink, font=font)
        img = img.rotate(float(rng.uniform(-8, 8)), expand=False, fillcolor=bg)

    arr = np.array(img, dtype=np.float32)
    # Ruído gaussiano leve
    arr += rng.normal(0, rng.uniform(0, 12), arr.shape)
    arr = np.clip(arr, 0, 255)
    # Reduz para 28x28
    small = np.array(Image.fromarray(arr.astype(np.uint8)).resize((28, 28), Image.Resampling.BILINEAR))
    return small.astype(np.uint8)


def generate_dataset(n_per_class: int, seed: int = 42):
    """Gera (X, y) com n_per_class amostras por classe. X normalizado [0,1] shape (N,28,28,1); y one-hot."""
    images, labels = [], []
    # counter garante seeds únicas por amostra; multiplicar por 1000 é seguro enquanto n_per_class < 1000.
    counter = seed * 1000
    for class_idx, char in enumerate(CLASSES):
        for _ in range(n_per_class):
            images.append(render_char(char, seed=counter))
            labels.append(class_idx)
            counter += 1
    X = np.array(images, dtype=np.float32)[..., np.newaxis] / 255.0
    y = np.zeros((len(labels), NUM_CLASSES), dtype=np.float32)
    y[np.arange(len(labels)), labels] = 1.0
    return X, y
