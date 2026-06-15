from nutri_vision.data.classes import CLASSES, NUM_CLASSES, char_to_index, index_to_char


def test_classes_contem_digitos_simbolos_e_blank():
    for d in "0123456789":
        assert d in CLASSES
    for sym in [".", ",", "g", "mg", "blank"]:
        assert sym in CLASSES
    assert NUM_CLASSES == 15


def test_mapeamento_char_index_e_inverso():
    assert index_to_char(char_to_index("7")) == "7"
    assert char_to_index("blank") == CLASSES.index("blank")


import numpy as np
from nutri_vision.data.synth import render_char, generate_dataset
from nutri_vision.data.classes import NUM_CLASSES


def test_render_char_retorna_imagem_28x28_uint8():
    img = render_char("8", seed=1)
    assert img.shape == (28, 28)
    assert img.dtype == np.uint8


def test_generate_dataset_shapes_e_determinismo():
    X1, y1 = generate_dataset(n_per_class=3, seed=42)
    X2, y2 = generate_dataset(n_per_class=3, seed=42)
    assert X1.shape == (3 * NUM_CLASSES, 28, 28, 1)
    assert y1.shape == (3 * NUM_CLASSES, NUM_CLASSES)  # one-hot
    assert np.array_equal(X1, X2)  # mesma seed → mesmo dado
    assert X1.max() <= 1.0 and X1.min() >= 0.0  # normalizado
