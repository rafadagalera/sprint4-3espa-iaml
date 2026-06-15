import numpy as np
from nutri_vision.vision.pipeline import tokens_to_value, group_tokens_by_line


def test_tokens_to_value_inteiro():
    assert tokens_to_value(["2", "4", "0"]) == 240.0


def test_tokens_to_value_decimal_com_virgula():
    assert tokens_to_value(["1", "2", ",", "5"]) == 12.5


def test_tokens_to_value_ignora_unidade_e_blank():
    assert tokens_to_value(["4", "1", "0", "mg"]) == 410.0
    assert tokens_to_value(["blank", "8"]) == 8.0


def test_group_tokens_by_line():
    # (char, line) → agrupa por linha preservando ordem
    items = [("2", 0), ("4", 0), ("0", 0), ("1", 1), ("2", 1)]
    groups = group_tokens_by_line(items)
    assert groups == [["2", "4", "0"], ["1", "2"]]


def test_read_label_end_to_end_numero_sintetico(tmp_path):
    """Renderiza uma linha '240' com o synth, salva, e verifica que o pipeline a lê."""
    import cv2
    from nutri_vision.data.synth import render_char
    from nutri_vision.model.cnn import build_model
    from nutri_vision.data.synth import generate_dataset

    # Treina um modelo minúsculo só para o teste (rápido, determinístico)
    X, y = generate_dataset(n_per_class=150, seed=7)
    model = build_model(15)
    model.fit(X, y, epochs=12, batch_size=128, verbose=0)

    # Monta uma imagem com "240" (três dígitos lado a lado), fundo claro
    digits = [render_char(d, seed=900 + i) for i, d in enumerate("240")]
    # inverte para fundo claro/tinta escura já é o formato de render_char
    canvas = np.full((40, 130), 245, dtype=np.uint8)
    for i, dimg in enumerate(digits):
        big = cv2.resize(dimg, (30, 30))
        canvas[5:35, 10 + i * 40:40 + i * 40] = big
    path = tmp_path / "linha.png"
    cv2.imwrite(str(path), canvas)

    from nutri_vision.vision.pipeline import read_label
    result = read_label(str(path), model=model)
    # primeiro campo canônico (porcao_g) recebe o valor da primeira linha
    assert result["porcao_g"] == 240.0
