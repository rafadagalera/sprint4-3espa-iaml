"""Demo CLI: roda o pipeline numa foto de rótulo e imprime o JSON + salva overlay."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_OVERLAY = str(_PROJECT_ROOT / "docs" / "evaluation" / "demo_overlay.png")

import cv2

from nutri_vision.vision.pipeline import read_label, load_classifier
from nutri_vision.vision.preprocess import load_image, to_binary
from nutri_vision.vision.segment import extract_chars


def main():
    parser = argparse.ArgumentParser(description="Lê a tabela nutricional de uma foto.")
    parser.add_argument("image", help="caminho da foto do rótulo")
    parser.add_argument("--overlay", default=_DEFAULT_OVERLAY,
                        help="onde salvar a imagem com as bboxes")
    args = parser.parse_args()

    model = load_classifier()
    result = read_label(args.image, model=model)
    print(json.dumps(result, indent=2, ensure_ascii=False))

    # Overlay das caixas detectadas
    img = load_image(args.image)
    binary = to_binary(img)
    for cb in extract_chars(binary):
        x, y, w, h = cb.bbox
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 200, 0), 1)
    Path(args.overlay).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.overlay, img)
    print(f"\nOverlay salvo em {args.overlay}")


if __name__ == "__main__":
    main()
