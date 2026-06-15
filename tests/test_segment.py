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


from nutri_vision.vision.segment import extract_chars, CharBox


def _make_line_image():
    # três blocos escuros (caracteres) numa linha, fundo claro
    img = np.full((40, 120), 240, dtype=np.uint8)
    for i, x in enumerate([10, 50, 90]):
        img[12:28, x:x + 16] = 20
    return img


def test_extract_chars_retorna_tres_crops_ordenados():
    from nutri_vision.vision.preprocess import to_binary
    binary = to_binary(_make_line_image())
    chars = extract_chars(binary)
    assert len(chars) == 3
    # ordenados por x (esquerda → direita)
    xs = [c.bbox[0] for c in chars]
    assert xs == sorted(xs)
    # cada crop é 28x28
    assert all(c.image.shape == (28, 28) for c in chars)


def test_charbox_tem_linha_atribuida():
    from nutri_vision.vision.preprocess import to_binary
    binary = to_binary(_make_line_image())
    chars = extract_chars(binary)
    assert all(c.line == chars[0].line for c in chars)  # mesma linha


def test_extract_chars_multiplas_linhas():
    # dois blocos em linha 0, dois blocos em linha 1 (separação vertical > line_tol)
    img = np.full((80, 120), 240, dtype=np.uint8)
    # linha 0: y=5..20
    for x in [10, 50]:
        img[5:20, x:x + 16] = 20
    # linha 1: y=50..65
    for x in [10, 50]:
        img[50:65, x:x + 16] = 20
    from nutri_vision.vision.preprocess import to_binary
    binary = to_binary(img)
    chars = extract_chars(binary)
    assert len(chars) == 4
    line_indices = [c.line for c in chars]
    assert line_indices[0] == line_indices[1]  # mesma linha
    assert line_indices[2] == line_indices[3]  # mesma linha
    assert line_indices[0] != line_indices[2]  # linhas diferentes
