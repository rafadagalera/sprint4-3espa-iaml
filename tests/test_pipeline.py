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
