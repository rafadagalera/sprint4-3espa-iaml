"""Segmentação de caracteres a partir de imagem binarizada (foreground branco)."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CharBox:
    image: np.ndarray          # crop 28x28 uint8 (foreground branco)
    bbox: tuple                # (x, y, w, h)
    line: int                  # índice da linha (agrupamento por Y)


def _normalize_crop(binary: np.ndarray, x, y, w, h) -> np.ndarray:
    """Recorta, centraliza em quadrado e redimensiona para 28x28."""
    crop = binary[y:y + h, x:x + w]
    side = max(w, h) + 6
    square = np.zeros((side, side), dtype=np.uint8)
    ox, oy = (side - w) // 2, (side - h) // 2
    square[oy:oy + h, ox:ox + w] = crop
    return cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)


def extract_chars(binary: np.ndarray, min_area: int = 20, line_tol: int = 15) -> list[CharBox]:
    """Extrai caracteres ordenados por linha (Y) e por X dentro da linha."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h < min_area:
            continue
        boxes.append((x, y, w, h))
    if not boxes:
        return []

    # Agrupar em linhas pelo centro Y
    boxes.sort(key=lambda b: b[1])
    lines, current = [], []
    line_y = boxes[0][1] + boxes[0][3] / 2
    for b in boxes:
        cy = b[1] + b[3] / 2
        if abs(cy - line_y) > line_tol:
            if current:
                lines.append(current)
            current = []
            line_y = b[1] + b[3] / 2  # ancora no primeiro box da nova linha
        current.append(b)
    if current:
        lines.append(current)

    result = []
    for line_idx, line in enumerate(lines):
        for x, y, w, h in sorted(line, key=lambda b: b[0]):
            result.append(CharBox(_normalize_crop(binary, x, y, w, h), (x, y, w, h), line_idx))
    return result
