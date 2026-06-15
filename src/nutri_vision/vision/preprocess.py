"""Pré-processamento de fotos de rótulos: cinza + binarização (foreground branco)."""
import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    """Converte para escala de cinza se for colorida."""
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def to_binary(image: np.ndarray) -> np.ndarray:
    """Binariza com Otsu invertido: texto escuro vira 255, fundo claro vira 0."""
    gray = to_gray(image)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def load_image(path: str) -> np.ndarray:
    """Carrega uma imagem do disco (BGR)."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return img
