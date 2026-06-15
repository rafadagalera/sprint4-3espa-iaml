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
