"""Pipeline completo: foto de rótulo → JSON nutricional."""
import json
from pathlib import Path

import numpy as np
from tensorflow import keras

from ..data.classes import CLASSES
from .preprocess import load_image, to_binary
from .segment import extract_chars

ARTIFACTS = Path(__file__).resolve().parents[3] / "artifacts"

# Ordem canônica de campos da tabela nutricional BR (linha → campo).
CANONICAL_FIELDS = [
    "porcao_g", "energia_kcal", "carboidratos_g", "proteinas_g",
    "gorduras_totais_g", "gorduras_saturadas_g", "fibras_g", "sodio_mg",
]


def tokens_to_value(tokens: list[str]) -> float:
    """Converte tokens de caractere num número. Ignora unidades e blank; vírgula→ponto."""
    digits = ""
    has_decimal = False
    for t in tokens:
        if t in "0123456789":
            digits += t
        elif t in (",", ".") and not has_decimal:
            digits += "."
            has_decimal = True
    return float(digits) if digits and any(c.isdigit() for c in digits) else 0.0


def group_tokens_by_line(items: list[tuple]) -> list[list[str]]:
    """items: lista de (char, line). Retorna listas de chars por linha, preservando ordem."""
    if not items:
        return []
    groups, current, cur_line = [], [], items[0][1]
    for char, line in items:
        if line != cur_line:
            groups.append(current)
            current = []
            cur_line = line
        current.append(char)
    groups.append(current)
    return groups


def load_classifier(model_path: Path = None):
    """Carrega o modelo Keras treinado."""
    model_path = model_path or (ARTIFACTS / "model.keras")
    return keras.models.load_model(model_path)


def _predict_chars(model, char_boxes):
    """Classifica cada CharBox. Retorna lista de (char, line).

    O segmentador produz crops com foreground branco (texto=255, fundo=0).
    O modelo foi treinado em imagens com fundo claro (~230-255) e tinta escura (~0-60),
    então invertemos os crops antes de enviar ao modelo.
    """
    if not char_boxes:
        return []
    X = np.array([255 - cb.image for cb in char_boxes], dtype=np.float32)[..., np.newaxis] / 255.0
    preds = model.predict(X, verbose=0).argmax(axis=1)
    return [(CLASSES[p], cb.line) for p, cb in zip(preds, char_boxes)]


def read_label(image_path: str, model=None) -> dict:
    """Lê uma foto de rótulo e retorna o JSON nutricional (campos na ordem canônica)."""
    model = model or load_classifier()
    binary = to_binary(load_image(image_path))
    char_boxes = extract_chars(binary)
    items = _predict_chars(model, char_boxes)
    lines = group_tokens_by_line(items)
    values = [tokens_to_value(line) for line in lines]
    result = {}
    for i, field in enumerate(CANONICAL_FIELDS):
        result[field] = values[i] if i < len(values) else 0.0
    return result


def save_json(data: dict, path: str):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False))
