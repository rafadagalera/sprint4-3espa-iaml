# nutri-vision Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Construir um pipeline de OCR que lê os valores de uma tabela nutricional a partir de uma foto, usando uma CNN (Keras) treinada do zero como reconhecedor de caracteres.

**Architecture:** Foto → pré-processamento e segmentação de caracteres com OpenCV → cada crop 28×28 classificado por uma CNN Keras (15 classes) → remontagem determinística dos tokens em um JSON nutricional. Treino com dataset sintético próprio (Pillow + augmentation); demo com fotos reais.

**Tech Stack:** Python 3, TensorFlow/Keras, OpenCV, Pillow, NumPy, Matplotlib/seaborn, pytest.

---

## File Structure

```
IA/
├── requirements.txt
├── README.md
├── src/nutri_vision/
│   ├── __init__.py
│   ├── data/synth.py            # gera dataset sintético de caracteres
│   ├── model/cnn.py             # arquitetura CNN
│   ├── train.py                 # treino + avaliação + plots
│   └── vision/
│       ├── preprocess.py        # foto → binarizada/deskew
│       ├── segment.py           # binarizada → crops 28×28 ordenados
│       └── pipeline.py          # foto → JSON nutricional
├── demo/run_demo.py             # CLI da demo
├── samples/                     # fotos reais (coleta própria)
├── artifacts/                   # model.keras, classes.json (gerados)
├── docs/evaluation/             # PNGs de resultado
└── tests/
    ├── test_synth.py
    ├── test_cnn.py
    ├── test_segment.py
    └── test_pipeline.py
```

Convenção (do CLAUDE.md do usuário): **código em inglês**, comentários/commits em português.

---

## Task 1: Setup do ambiente e estrutura do projeto

**Files:**
- Create: `requirements.txt`
- Create: `src/nutri_vision/__init__.py`, `src/nutri_vision/data/__init__.py`, `src/nutri_vision/model/__init__.py`, `src/nutri_vision/vision/__init__.py`, `tests/__init__.py`
- Create: `pytest.ini`

- [ ] **Step 1: Criar `requirements.txt`**

```
tensorflow==2.16.*
opencv-python-headless==4.10.*
pillow==10.*
numpy==1.26.*
matplotlib==3.8.*
seaborn==0.13.*
pytest==8.*
```

- [ ] **Step 2: Criar venv e instalar**

Run:
```bash
cd $HOME/estudos/challenge/2026-3espa/IA
python3 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -r requirements.txt
```
Expected: instalação conclui sem erro. (Pode levar alguns minutos pelo TensorFlow.)

- [ ] **Step 3: Criar os pacotes Python (arquivos `__init__.py` vazios)**

```bash
mkdir -p src/nutri_vision/data src/nutri_vision/model src/nutri_vision/vision tests demo samples artifacts docs/evaluation
touch src/nutri_vision/__init__.py src/nutri_vision/data/__init__.py src/nutri_vision/model/__init__.py src/nutri_vision/vision/__init__.py tests/__init__.py
```

- [ ] **Step 4: Criar `pytest.ini`** (para resolver imports do `src/`)

```ini
[pytest]
pythonpath = src
testpaths = tests
```

- [ ] **Step 5: Verificar imports**

Run: `.venv/bin/python -c "import tensorflow, cv2, PIL, numpy; print('ok')"`
Expected: imprime `ok`

- [ ] **Step 6: Commit**

```bash
git add requirements.txt pytest.ini src tests
git commit -m "chore: setup do ambiente e estrutura do nutri-vision"
```

---

## Task 2: Definição das classes (vocabulário do reconhecedor)

**Files:**
- Create: `src/nutri_vision/data/classes.py`
- Test: `tests/test_synth.py` (criado aqui, expandido na Task 3)

- [ ] **Step 1: Escrever o teste das classes**

Em `tests/test_synth.py`:
```python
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
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `.venv/bin/python -m pytest tests/test_synth.py -v`
Expected: FAIL com `ModuleNotFoundError: nutri_vision.data.classes`

- [ ] **Step 3: Implementar `classes.py`**

```python
"""Vocabulário de caracteres reconhecidos pela CNN."""

CLASSES = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
           ".", ",", "g", "mg", "blank"]
NUM_CLASSES = len(CLASSES)


def char_to_index(char: str) -> int:
    return CLASSES.index(char)


def index_to_char(index: int) -> str:
    return CLASSES[index]
```

- [ ] **Step 4: Rodar e ver passar**

Run: `.venv/bin/python -m pytest tests/test_synth.py -v`
Expected: PASS (2 testes)

- [ ] **Step 5: Commit**

```bash
git add src/nutri_vision/data/classes.py tests/test_synth.py
git commit -m "feat: vocabulário de classes da CNN (0-9, símbolos, blank)"
```

---

## Task 3: Geração do dataset sintético

**Files:**
- Create: `src/nutri_vision/data/synth.py`
- Test: `tests/test_synth.py` (expandir)

- [ ] **Step 1: Adicionar testes em `tests/test_synth.py`**

```python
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
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `.venv/bin/python -m pytest tests/test_synth.py -v`
Expected: FAIL com `ModuleNotFoundError: nutri_vision.data.synth`

- [ ] **Step 3: Implementar `synth.py`**

```python
"""Geração de dataset sintético de caracteres impressos de rótulos."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .classes import CLASSES, NUM_CLASSES, char_to_index

# Fontes sans-serif comuns em embalagens, disponíveis no sistema.
FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]

# Texto desenhado para cada classe (blank = vazio).
GLYPH = {c: c for c in CLASSES if c != "blank"}
GLYPH["blank"] = ""


def _available_fonts():
    import os
    return [p for p in FONT_PATHS if os.path.exists(p)] or [None]


def render_char(char: str, seed: int) -> np.ndarray:
    """Renderiza um caractere em imagem 28x28 uint8 (fundo claro, tinta escura) com augmentation."""
    rng = np.random.default_rng(seed)
    fonts = _available_fonts()
    canvas = 40  # renderiza maior, depois recorta/reduz
    bg = int(rng.integers(220, 256))
    img = Image.new("L", (canvas, canvas), color=bg)
    text = GLYPH[char]
    if text:
        font_path = fonts[int(rng.integers(0, len(fonts)))]
        size = int(rng.integers(24, 34))
        font = ImageFont.truetype(font_path, size) if font_path else ImageFont.load_default()
        draw = ImageDraw.Draw(img)
        bbox = draw.textbbox((0, 0), text, font=font)
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x = (canvas - w) / 2 - bbox[0] + rng.integers(-2, 3)
        y = (canvas - h) / 2 - bbox[1] + rng.integers(-2, 3)
        ink = int(rng.integers(0, 60))
        draw.text((x, y), text, fill=ink, font=font)
        img = img.rotate(float(rng.uniform(-8, 8)), expand=False, fillcolor=bg)

    arr = np.array(img, dtype=np.float32)
    # Ruído gaussiano leve
    arr += rng.normal(0, rng.uniform(0, 12), arr.shape)
    arr = np.clip(arr, 0, 255)
    # Reduz para 28x28
    small = np.array(Image.fromarray(arr.astype(np.uint8)).resize((28, 28), Image.BILINEAR))
    return small.astype(np.uint8)


def generate_dataset(n_per_class: int, seed: int = 42):
    """Gera (X, y) com n_per_class amostras por classe. X normalizado [0,1] shape (N,28,28,1); y one-hot."""
    images, labels = [], []
    counter = seed * 1000
    for class_idx, char in enumerate(CLASSES):
        for _ in range(n_per_class):
            images.append(render_char(char, seed=counter))
            labels.append(class_idx)
            counter += 1
    X = np.array(images, dtype=np.float32)[..., np.newaxis] / 255.0
    y = np.zeros((len(labels), NUM_CLASSES), dtype=np.float32)
    y[np.arange(len(labels)), labels] = 1.0
    return X, y
```

- [ ] **Step 4: Rodar e ver passar**

Run: `.venv/bin/python -m pytest tests/test_synth.py -v`
Expected: PASS (4 testes)

- [ ] **Step 5: Inspeção visual rápida (opcional, sanity check)**

Run:
```bash
.venv/bin/python -c "
from nutri_vision.data.synth import render_char
from PIL import Image
import numpy as np, sys; sys.path.insert(0,'src')
Image.fromarray(np.hstack([render_char(c, i) for i,c in enumerate('240,5g')])).save('/tmp/synth_check.png')
print('salvo /tmp/synth_check.png')
"
```
Expected: gera imagem; abrir e conferir que os caracteres são legíveis.

- [ ] **Step 6: Commit**

```bash
git add src/nutri_vision/data/synth.py tests/test_synth.py
git commit -m "feat: geração de dataset sintético de caracteres com augmentation"
```

---

## Task 4: Arquitetura da CNN

**Files:**
- Create: `src/nutri_vision/model/cnn.py`
- Test: `tests/test_cnn.py`

- [ ] **Step 1: Escrever o teste**

Em `tests/test_cnn.py`:
```python
from nutri_vision.model.cnn import build_model


def test_build_model_output_shape():
    model = build_model(n_classes=15)
    assert model.input_shape == (None, 28, 28, 1)
    assert model.output_shape == (None, 15)


def test_build_model_compilado():
    model = build_model(n_classes=15)
    assert model.optimizer is not None  # compilado
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `.venv/bin/python -m pytest tests/test_cnn.py -v`
Expected: FAIL com `ModuleNotFoundError: nutri_vision.model.cnn`

- [ ] **Step 3: Implementar `cnn.py`**

```python
"""Arquitetura da CNN reconhecedora de caracteres."""
from tensorflow import keras
from tensorflow.keras import layers


def build_model(n_classes: int) -> keras.Model:
    """CNN Sequential: 2 blocos conv + dense. Input 28x28x1, output softmax n_classes."""
    model = keras.Sequential([
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
```

- [ ] **Step 4: Rodar e ver passar**

Run: `.venv/bin/python -m pytest tests/test_cnn.py -v`
Expected: PASS (2 testes)

- [ ] **Step 5: Commit**

```bash
git add src/nutri_vision/model/cnn.py tests/test_cnn.py
git commit -m "feat: arquitetura da CNN (2 blocos conv + dense)"
```

---

## Task 5: Treino + avaliação + gráficos

**Files:**
- Create: `src/nutri_vision/train.py`
- Output: `artifacts/model.keras`, `artifacts/classes.json`, `docs/evaluation/training_curves.png`, `docs/evaluation/confusion_matrix.png`

> Sem teste unitário formal (é um script de orquestração); a validação é o resultado do treino.

- [ ] **Step 1: Implementar `train.py`**

```python
"""Treina a CNN no dataset sintético e salva modelo + gráficos de avaliação."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix  # vem com tensorflow? não — usar numpy abaixo
from tensorflow import keras

from nutri_vision.data.classes import CLASSES, NUM_CLASSES
from nutri_vision.data.synth import generate_dataset
from nutri_vision.model.cnn import build_model

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
EVAL = ROOT / "docs" / "evaluation"


def _confusion(y_true, y_pred, n):
    m = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


def main(n_per_class: int = 2000, seed: int = 42):
    ARTIFACTS.mkdir(exist_ok=True)
    EVAL.mkdir(parents=True, exist_ok=True)

    X, y = generate_dataset(n_per_class=n_per_class, seed=seed)
    # Split estratificado simples por embaralhamento determinístico
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    cut = int(0.8 * len(X))
    Xtr, ytr, Xval, yval = X[:cut], y[:cut], X[cut:], y[cut:]

    model = build_model(NUM_CLASSES)
    model.summary()
    history = model.fit(
        Xtr, ytr, validation_data=(Xval, yval),
        epochs=30, batch_size=256,
        callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
        verbose=2,
    )

    # Salvar modelo + classes
    model.save(ARTIFACTS / "model.keras")
    (ARTIFACTS / "classes.json").write_text(json.dumps(CLASSES))

    # Curvas de treino
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(history.history["loss"], label="train")
    ax[0].plot(history.history["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(history.history["accuracy"], label="train")
    ax[1].plot(history.history["val_accuracy"], label="val")
    ax[1].set_title("Accuracy"); ax[1].legend()
    fig.savefig(EVAL / "training_curves.png", dpi=120, bbox_inches="tight")

    # Matriz de confusão no val set
    y_pred = model.predict(Xval).argmax(axis=1)
    y_true = yval.argmax(axis=1)
    cm = _confusion(y_true, y_pred, NUM_CLASSES)
    acc = (y_pred == y_true).mean()
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=CLASSES, yticklabels=CLASSES, cmap="Blues")
    plt.title(f"Matriz de confusão (val acc={acc:.4f})")
    plt.ylabel("Real"); plt.xlabel("Predito")
    plt.savefig(EVAL / "confusion_matrix.png", dpi=120, bbox_inches="tight")

    print(f"\nVal accuracy: {acc:.4f}")
    print(f"Modelo salvo em {ARTIFACTS / 'model.keras'}")


if __name__ == "__main__":
    main()
```

> **Nota:** remover a linha `from sklearn.metrics import confusion_matrix` — não usamos sklearn (a matriz é calculada por `_confusion`). Deixe apenas a função `_confusion`. (Corrigir antes de rodar para não adicionar dependência.)

- [ ] **Step 2: Corrigir o import desnecessário**

Remover a linha `from sklearn.metrics import confusion_matrix` de `train.py`.

- [ ] **Step 3: Treino rápido de fumaça (smoke) para validar o script**

Run: `.venv/bin/python -c "import sys; sys.path.insert(0,'src'); from nutri_vision.train import main; main(n_per_class=50)"`
Expected: roda poucas épocas, imprime `Val accuracy`, cria `artifacts/model.keras` e os 2 PNGs em `docs/evaluation/`.

- [ ] **Step 4: Treino completo**

Run: `.venv/bin/python -c "import sys; sys.path.insert(0,'src'); from nutri_vision.train import main; main()"`
Expected: `Val accuracy > 0.97`. Conferir os PNGs gerados.

- [ ] **Step 5: Commit**

```bash
git add src/nutri_vision/train.py docs/evaluation/training_curves.png docs/evaluation/confusion_matrix.png artifacts/classes.json
git commit -m "feat: script de treino da CNN com avaliação e gráficos"
```

> `artifacts/model.keras` é ignorado pelo `.gitignore` (binário grande). `classes.json` é versionado.

---

## Task 6: Pré-processamento da imagem (OpenCV)

**Files:**
- Create: `src/nutri_vision/vision/preprocess.py`
- Test: `tests/test_segment.py` (criado aqui)

- [ ] **Step 1: Escrever o teste**

Em `tests/test_segment.py`:
```python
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
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `.venv/bin/python -m pytest tests/test_segment.py -v`
Expected: FAIL com `ModuleNotFoundError: nutri_vision.vision.preprocess`

- [ ] **Step 3: Implementar `preprocess.py`**

```python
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
```

- [ ] **Step 4: Rodar e ver passar**

Run: `.venv/bin/python -m pytest tests/test_segment.py -v`
Expected: PASS (1 teste)

- [ ] **Step 5: Commit**

```bash
git add src/nutri_vision/vision/preprocess.py tests/test_segment.py
git commit -m "feat: pré-processamento e binarização de imagem (OpenCV)"
```

---

## Task 7: Segmentação de caracteres (OpenCV)

**Files:**
- Create: `src/nutri_vision/vision/segment.py`
- Test: `tests/test_segment.py` (expandir)

- [ ] **Step 1: Adicionar testes em `tests/test_segment.py`**

```python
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
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `.venv/bin/python -m pytest tests/test_segment.py -v`
Expected: FAIL com `ImportError: cannot import name 'extract_chars'`

- [ ] **Step 3: Implementar `segment.py`**

```python
"""Segmentação de caracteres a partir de imagem binarizada (foreground branco)."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CharBox:
    image: np.ndarray          # crop 28x28 uint8 (foreground branco)
    bbox: tuple                # (x, y, w, h)
    line: int                  # índice da linha (agrupamento por Y)


def _normalize_crop(binary: np.ndarray, x, y, w, h) -> np.ndarray:
    """Recorta, centraliza em quadrado e redimensiona para 28x28."""
    crop = binary[y:y + h, x:x + w]
    side = max(w, h) + 6
    square = np.zeros((side, side), dtype=np.uint8)
    ox, oy = (side - w) // 2, (side - h) // 2
    square[oy:oy + h, ox:ox + w] = crop
    return cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)


def extract_chars(binary: np.ndarray, min_area: int = 20, line_tol: int = 15) -> list[CharBox]:
    """Extrai caracteres ordenados por linha (Y) e por X dentro da linha."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h < min_area:
            continue
        boxes.append((x, y, w, h))
    if not boxes:
        return []

    # Agrupar em linhas pelo centro Y
    boxes.sort(key=lambda b: b[1])
    lines, current, line_y = [], [], boxes[0][1]
    for b in boxes:
        cy = b[1] + b[3] / 2
        if abs(cy - line_y) > line_tol and current:
            lines.append(current)
            current = []
        current.append(b)
        line_y = cy
    if current:
        lines.append(current)

    result = []
    for line_idx, line in enumerate(lines):
        for x, y, w, h in sorted(line, key=lambda b: b[0]):
            result.append(CharBox(_normalize_crop(binary, x, y, w, h), (x, y, w, h), line_idx))
    return result
```

- [ ] **Step 4: Rodar e ver passar**

Run: `.venv/bin/python -m pytest tests/test_segment.py -v`
Expected: PASS (3 testes)

- [ ] **Step 5: Commit**

```bash
git add src/nutri_vision/vision/segment.py tests/test_segment.py
git commit -m "feat: segmentação de caracteres com contornos OpenCV"
```

---

## Task 8: Pipeline foto → JSON nutricional

**Files:**
- Create: `src/nutri_vision/vision/pipeline.py`
- Test: `tests/test_pipeline.py`

> O pipeline carrega o modelo treinado. O teste injeta um classificador fake para não
> depender do `artifacts/model.keras` no CI, validando a lógica de remontagem.

- [ ] **Step 1: Escrever o teste**

Em `tests/test_pipeline.py`:
```python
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
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `.venv/bin/python -m pytest tests/test_pipeline.py -v`
Expected: FAIL com `ModuleNotFoundError: nutri_vision.vision.pipeline`

- [ ] **Step 3: Implementar `pipeline.py`**

```python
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
    for t in tokens:
        if t in "0123456789":
            digits += t
        elif t in (",", "."):
            digits += "."
    return float(digits) if digits else 0.0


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
    """Classifica cada CharBox. Retorna lista de (char, line)."""
    if not char_boxes:
        return []
    X = np.array([cb.image for cb in char_boxes], dtype=np.float32)[..., np.newaxis] / 255.0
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
    for field, value in zip(CANONICAL_FIELDS, values):
        result[field] = value
    return result


def save_json(data: dict, path: str):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False))
```

- [ ] **Step 4: Rodar e ver passar**

Run: `.venv/bin/python -m pytest tests/test_pipeline.py -v`
Expected: PASS (4 testes)

- [ ] **Step 5: Rodar a suíte inteira**

Run: `.venv/bin/python -m pytest -v`
Expected: todos passam.

- [ ] **Step 6: Commit**

```bash
git add src/nutri_vision/vision/pipeline.py tests/test_pipeline.py
git commit -m "feat: pipeline foto→JSON nutricional com remontagem de tokens"
```

---

## Task 9: Demo CLI + teste end-to-end com imagem sintética

**Files:**
- Create: `demo/run_demo.py`
- Test: `tests/test_pipeline.py` (adicionar teste end-to-end usando synth)

- [ ] **Step 1: Adicionar teste end-to-end em `tests/test_pipeline.py`**

```python
def test_read_label_end_to_end_numero_sintetico(tmp_path):
    """Renderiza uma linha '240' com o synth, salva, e verifica que o pipeline a lê."""
    import cv2
    from nutri_vision.data.synth import render_char
    from nutri_vision.model.cnn import build_model
    from nutri_vision.data.synth import generate_dataset

    # Treina um modelo minúsculo só para o teste (rápido, determinístico)
    X, y = generate_dataset(n_per_class=80, seed=7)
    model = build_model(15)
    model.fit(X, y, epochs=8, batch_size=128, verbose=0)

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
```

> Este teste é mais pesado (treina um modelo pequeno). Aceitável: valida o caminho
> completo sem depender de artefato externo. Se o CI for sensível a tempo, marcar com
> `@pytest.mark.slow`.

- [ ] **Step 2: Rodar e ver passar**

Run: `.venv/bin/python -m pytest tests/test_pipeline.py::test_read_label_end_to_end_numero_sintetico -v`
Expected: PASS (pode levar ~15-30s pelo treino).

- [ ] **Step 3: Implementar `demo/run_demo.py`**

```python
"""Demo CLI: roda o pipeline numa foto de rótulo e imprime o JSON + salva overlay."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2

from nutri_vision.vision.pipeline import read_label, load_classifier
from nutri_vision.vision.preprocess import load_image, to_binary
from nutri_vision.vision.segment import extract_chars


def main():
    parser = argparse.ArgumentParser(description="Lê a tabela nutricional de uma foto.")
    parser.add_argument("image", help="caminho da foto do rótulo")
    parser.add_argument("--overlay", default="docs/evaluation/demo_overlay.png",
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
```

- [ ] **Step 4: Rodar a demo numa foto real (manual, requer fotos em samples/)**

Run: `.venv/bin/python demo/run_demo.py samples/<sua_foto>.jpg`
Expected: imprime JSON nutricional e salva `docs/evaluation/demo_overlay.png`.

> Se ainda não houver fotos reais em `samples/`, este passo fica pendente até a coleta.
> O teste end-to-end sintético (Step 1-2) já valida o pipeline sem foto real.

- [ ] **Step 5: Commit**

```bash
git add demo/run_demo.py tests/test_pipeline.py
git commit -m "feat: demo CLI e teste end-to-end do pipeline"
```

---

## Task 10: README cobrindo os 9 itens da entrega

**Files:**
- Create: `README.md`

- [ ] **Step 1: Escrever o `README.md`**

Estrutura obrigatória (mapeia os itens da Sprint 4):
```markdown
# nutri-vision — Reconhecimento de Informações Nutricionais (CNN)

> Sprint 4 — Challenge 2026 (3ESPA). Usa uma CNN para reconhecer os valores de uma
> tabela nutricional a partir de uma foto.

## 1. Problema
[texto da seção 1 do spec]

## 2. O que a IA faz
[detectar/classificar/reconhecer — a CNN reconhece caracteres; pipeline lê os números]
[diagrama do fluxo]

## 3. Dados
- Treino/val: dataset sintético próprio (Pillow + augmentation)
- Teste/demo: coleta própria (fotos de rótulos em samples/)

## 4. Origem das imagens
[sintético gerado por código + coleta própria]

## 5. Modelo
[CNN classificadora de caractere, 15 classes]

## 6. Ferramenta utilizada
TensorFlow/Keras, OpenCV, Pillow, NumPy, Matplotlib/seaborn.

## 7. Estrutura básica da CNN
[bloco de código com a arquitetura + model.summary()]

## 8. Resultados
- Val accuracy: <valor> (preencher após Task 5)
- ![curvas](docs/evaluation/training_curves.png)
- ![matriz](docs/evaluation/confusion_matrix.png)
- ![demo](docs/evaluation/demo_overlay.png)

## 9. Código e como rodar
\`\`\`bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -c "import sys; sys.path.insert(0,'src'); from nutri_vision.train import main; main()"  # treina
.venv/bin/python demo/run_demo.py samples/foto.jpg                                                       # demo
.venv/bin/python -m pytest                                                                               # testes
\`\`\`

## Integrantes
Rafael Nascimento — RM553117; Luis Alberto — RM553507; Beatriz Rocha — RM553455; Isabelle Torriceli — RM552806.
```

Preencher os valores reais de resultado após rodar a Task 5.

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: README cobrindo os 9 itens da entrega da Sprint 4"
```

---

## Self-Review (cobertura do spec)

- Problema → README §1, spec §1 ✓
- O que a IA faz → Task 8 (pipeline) + README §2 ✓
- Dados / origem → Task 3 (synth) + samples/ + README §3-4 ✓
- Modelo → Task 4 (cnn.py) + README §5 ✓
- Ferramenta → requirements.txt + README §6 ✓
- Estrutura da CNN → Task 4 + README §7 ✓
- Resultados → Task 5 (plots/accuracy) + README §8 ✓
- Código → todo o `src/` + Task 9 demo ✓
- Link/print/arquivo → docs/evaluation/*.png (overlay, curvas, matriz) ✓
- Classes incluindo `.` `,` `g` `mg` `blank` → Task 2 ✓
- Segmentação OpenCV → Tasks 6-7 ✓
- Remontagem determinística → Task 8 ✓
- Testes determinísticos sem foto real → Tasks 3,4,6,7,8,9 ✓

Tipos/assinaturas consistentes entre tasks: `CharBox(image, bbox, line)`, `extract_chars`,
`read_label(image_path, model)`, `tokens_to_value`, `group_tokens_by_line`, `build_model(n_classes)`,
`generate_dataset(n_per_class, seed)` — verificados, sem divergência.
