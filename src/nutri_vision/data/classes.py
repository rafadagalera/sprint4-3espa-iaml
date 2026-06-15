"""Vocabulário de caracteres reconhecidos pela CNN."""

CLASSES = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
           ".", ",", "g", "mg", "blank"]
NUM_CLASSES = len(CLASSES)


def char_to_index(char: str) -> int:
    return CLASSES.index(char)


def index_to_char(index: int) -> str:
    return CLASSES[index]
