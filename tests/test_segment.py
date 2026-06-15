import numpy as np
from nutri_vision.vision.preprocess import to_binary


def test_to_binary_retorna_imagem_binaria():
    # imagem cinza com um retângulo escuro no meio
    img = np.full((50, 50), 240, dtype=np.uint8)
    img[10:40, 10:40] = 30
    binary = to_binary(img)
    assert binary.shape == (50, 50)
    assert set(np.unique(binary)).issubset({0, 255})
    # tinta (texto) vira branco no foreground (255), fundo preto (0)
    assert binary[25, 25] == 255
    assert binary[2, 2] == 0
