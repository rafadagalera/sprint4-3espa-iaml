# nutri-vision — Reconhecimento de Informações Nutricionais (CNN)

> Sprint 4 — Challenge 2026 (3ESPA). Usa uma CNN para reconhecer os valores de uma
> tabela nutricional a partir de uma foto.

## 1. Problema
Tabelas nutricionais em embalagens de alimentos contêm informações importantes para a saúde (calorias, carboidratos, proteínas, gorduras, sódio, fibras), mas extrair esses dados manualmente de fotos é lento e sujeito a erros. O nutri-vision automatiza essa leitura usando visão computacional e aprendizado profundo.

## 2. O que a IA faz
A CNN classifica cada caractere segmentado da tabela nutricional em uma de 15 classes (dígitos 0-9, ponto, vírgula, "g", "mg", "blank"). O pipeline completo é:

```
Foto → OpenCV (binarização Otsu + detecção de contornos) → crops 28×28
    → CNN Keras (classificação de caractere) → remontagem dos tokens → JSON nutricional
```

## 3. Dados
- **Treino/val:** dataset sintético próprio gerado por código (Pillow + augmentation): variação de fonte, tamanho, posição, rotação ±8°, ruído gaussiano. 2 000 amostras/classe, 15 classes = 30 000 imagens.
- **Teste/demo:** coleta própria (fotos de rótulos reais em `samples/`).

## 4. Origem das imagens
Geradas sinteticamente por `src/nutri_vision/data/synth.py` usando Pillow com fontes DejaVu e Liberation (pacotes do sistema). Demo com fotos próprias coletadas em `samples/`.

## 5. Modelo
CNN classificadora de caractere com 15 classes. Entrada: imagem 28×28×1 (escala de cinza, normalizada).

## 6. Ferramenta utilizada
TensorFlow 2.16 / Keras, OpenCV 4.10, Pillow 10, NumPy 1.26, Matplotlib 3.8, Seaborn 0.13, pytest 8.

## 7. Estrutura básica da CNN

```python
keras.Sequential([
    keras.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, 3, activation="relu", padding="same"),
    layers.MaxPooling2D(2),
    layers.Conv2D(64, 3, activation="relu", padding="same"),
    layers.MaxPooling2D(2),
    layers.Flatten(),
    layers.Dropout(0.3),
    layers.Dense(128, activation="relu"),
    layers.Dense(15, activation="softmax"),  # 15 classes
])
```

Compilada com Adam (lr=1e-3) e categorical crossentropy.

## 8. Resultados
- **Val accuracy: 1.0000** (dataset sintético, 20 épocas — EarlyStopping com patience=5)
- Curvas de treino: ![curvas](docs/evaluation/training_curves.png)
- Matriz de confusão: ![matriz](docs/evaluation/confusion_matrix.png)
- Overlay demo: `docs/evaluation/demo_overlay.png` (gerado ao rodar a demo com foto real)

## 9. Código e como rodar

```bash
# 1. Instalar dependências
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 2. Treinar o modelo
.venv/bin/python -c "import sys; sys.path.insert(0,'src'); from nutri_vision.train import main; main()"

# 3. Demo com foto real
.venv/bin/python demo/run_demo.py samples/foto.jpg

# 4. Rodar testes
.venv/bin/python -m pytest
```

## Integrantes
Rafael Nascimento — RM553117; Luis Alberto — RM553507; Beatriz Rocha — RM553455; Isabelle Torriceli — RM552806.
