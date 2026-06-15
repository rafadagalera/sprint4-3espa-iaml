# Spec — nutri-vision: Reconhecimento de Informações Nutricionais via CNN

> Sprint 4 — MLP / Challenge 2026 (3ESPA). Entrega: usar uma CNN em um problema de
> imagem. Projeto standalone, inspirado na arquitetura do projeto Helfy
> (`services/score-engine`) e conectado conceitualmente à task SCRUM-16
> ("Scan de Infos Nutricionais").

## 1. Problema

Apps de nutrição (como o **Helfy**) exigem que o usuário digite manualmente os valores
nutricionais de cada produto. Isso é lento e propenso a erro, reduzindo o engajamento.

**Objetivo:** uma IA que, a partir de uma **foto da tabela nutricional** de um rótulo,
lê automaticamente os valores (energia, proteínas, carboidratos, gorduras, sódio, etc.)
e devolve um JSON estruturado pronto para consumo por uma API de produto.

## 2. O que a IA faz

Pipeline de OCR onde **uma CNN treinada do zero é o reconhecedor de caracteres**.
A segmentação (OpenCV clássico) e a remontagem dos números são determinísticas em volta
da CNN.

```
Foto do rótulo
   │  (1) Pré-processamento OpenCV: escala de cinza, deskew, binarização (Otsu/adaptativa)
   ▼
Recorte da tabela + linhas (calorias, proteína, ...)
   │  (2) Segmentação OpenCV: contornos / projeção → caixas de cada caractere
   ▼
Crops 28×28 de cada dígito/símbolo
   │  (3) CNN (Keras) classifica cada crop → classe
   ▼
Reagrupamento espacial → tokens → números → dicionário nutricional
   ▼
JSON: { "energia_kcal": 240, "proteinas_g": 12, "sodio_mg": 410, ... }
```

A CNN é o núcleo: **classificação de caractere isolado**. Justificativa para CNN (e não
regras): a aparência dos caracteres varia muito (fonte, iluminação, blur, ruído, leve
rotação); uma CNN generaliza para variações não vistas, o que regras de template-matching
não fazem.

## 3. Dados

### 3.1 Treino e validação — sintético
Gerados em `data/synth.py`:
- Cada amostra é um caractere renderizado (Pillow) com uma de várias **fontes comuns de
  embalagem** (sans-serif: DejaVu Sans, Liberation, etc., disponíveis no sistema).
- **Augmentation** para casar com fotos reais: blur gaussiano leve, ruído sal-e-pimenta,
  variação de contraste/brilho, rotação ±8°, leve deslocamento/escala.
- Saída: imagens 28×28 em escala de cinza + label da classe.
- Volume alvo: ~2.000 amostras por classe (≈30k total), split 80/20 treino/val por
  geração estratificada.
- **Reprodutível:** seed fixa (passada por parâmetro, não `random()` global).

### 3.2 Teste end-to-end — coleta própria
~10–20 **fotos reais** de rótulos em `samples/`, usadas só para a demonstração
end-to-end do pipeline (não entram no treino). Para cada uma, um JSON de gabarito
opcional em `samples/expected/` permite medir acerto na demo.

### 3.3 Origem das imagens (item da entrega)
- Treino: **dataset sintético próprio** (gerado por código).
- Teste/demo: **coleta própria** (fotos de rótulos reais).

## 4. Classes da CNN

15 classes:
`0 1 2 3 4 5 6 7 8 9` + `.` (ponto) + `,` (vírgula) + `g` + `mg` + `blank`
(ruído/segmento vazio — descartado na remontagem).

> Decisão: incluir `.` `,` `g` `mg` além de 0–9 para que o pipeline distinga
> separador decimal e unidade sem heurística extra. `blank` reduz falsos positivos da
> segmentação.

## 5. Estrutura básica da CNN (Keras Sequential)

```
Input 28×28×1
Conv2D(32, 3×3, relu, padding="same") → MaxPool 2×2
Conv2D(64, 3×3, relu, padding="same") → MaxPool 2×2
Flatten → Dropout(0.3)
Dense(128, relu) → Dense(N_classes=15, softmax)
```

- Loss: `categorical_crossentropy`. Otimizador: `Adam(1e-3)`.
- `EarlyStopping(patience=5, restore_best_weights=True)` no val_loss.
- Normalização: pixels /255.0.
- Artefato salvo: `artifacts/model.keras` + `artifacts/classes.json`.

## 6. Componentes (unidades isoladas e testáveis)

| Módulo | Responsabilidade | Depende de |
|---|---|---|
| `src/nutri_vision/data/synth.py` | Gera dataset sintético de caracteres (28×28) + labels | Pillow, numpy |
| `src/nutri_vision/model/cnn.py` | Define a arquitetura CNN (`build_model(n_classes)`) | tensorflow |
| `src/nutri_vision/train.py` | Treina, valida, salva modelo + curvas + matriz de confusão | cnn, synth |
| `src/nutri_vision/vision/preprocess.py` | Foto → imagem binarizada/deskew | opencv |
| `src/nutri_vision/vision/segment.py` | Imagem binarizada → lista de crops 28×28 + bbox (ordem espacial) | opencv |
| `src/nutri_vision/vision/pipeline.py` | Orquestra: foto → crops → CNN → JSON nutricional | preprocess, segment, model |
| `demo/run_demo.py` | CLI: roda o pipeline numa foto, imprime JSON + salva overlay das bboxes | pipeline |
| `demo/demo.ipynb` | Notebook didático com a demo visual | pipeline |

**Interfaces principais:**
- `synth.generate_dataset(n_per_class, seed) -> (X, y, classes)`
- `cnn.build_model(n_classes) -> keras.Model`
- `segment.extract_chars(binary_img) -> list[CharBox]` (CharBox: crop 28×28 + bbox + linha)
- `pipeline.read_label(image_path) -> dict` (JSON nutricional)

## 7. Remontagem (tokens → nutrição)

Determinístico em `pipeline.py`:
1. Agrupa CharBoxes por linha (clustering por coordenada Y).
2. Ordena por X dentro da linha → string de tokens (ex: `"240"`, `"12,5g"`).
3. Casa a linha com o campo nutricional por **palavras-âncora** opcionais detectadas
   (heurística simples por posição/ordem das linhas da tabela; MVP pode assumir ordem
   canônica BR: porção, energia, carboidratos, proteínas, gorduras totais, saturadas,
   fibras, sódio).
4. Converte tokens numéricos (vírgula → ponto decimal) → `float`/`int`.

> O foco da nota da Sprint é a CNN. A remontagem é mantida simples e honesta: o README
> deixa claro o que é CNN (reconhecimento) e o que é heurística determinística (montagem).

## 8. Resultados (item da entrega)

- Acurácia de classificação de caractere no val set sintético (alvo > 97%).
- `docs/evaluation/training_curves.png` — loss/accuracy por época.
- `docs/evaluation/confusion_matrix.png` — matriz de confusão das 15 classes.
- `docs/evaluation/demo_overlay.png` — foto real com bboxes + JSON extraído (print da entrega).
- Tabela de métricas no README.

## 9. Ferramentas utilizadas (item da entrega)

| Ferramenta | Papel |
|---|---|
| TensorFlow / Keras | Definição e treino da CNN |
| OpenCV | Pré-processamento e segmentação de caracteres |
| Pillow | Geração do dataset sintético |
| NumPy | Operações numéricas / arrays de imagem |
| Matplotlib + seaborn | Curvas de treino e matriz de confusão |
| pytest | Testes das unidades |

## 10. Testes

- `test_synth.py`: `generate_dataset` retorna shapes `(N,28,28,1)` / labels válidos / classes esperadas.
- `test_segment.py`: numa fixture sintética com 3 caracteres, retorna 3 crops na ordem espacial correta.
- `test_pipeline.py`: fixture sintética de uma linha "240 kcal" → pipeline reconhece `240` no campo energia.
- `test_cnn.py`: `build_model(15)` compila e tem output shape `(None,15)`.

> Os testes de segmentação/pipeline usam imagens-fixture **geradas pelo próprio synth**
> (sem depender de fotos reais), garantindo determinismo no CI.

## 11. Estrutura de diretórios

```
IA/
├── README.md                      # cobre os 9 itens da entrega
├── requirements.txt
├── src/nutri_vision/
│   ├── data/synth.py
│   ├── model/cnn.py
│   ├── vision/{preprocess,segment,pipeline}.py
│   └── train.py
├── demo/{run_demo.py, demo.ipynb}
├── samples/                       # fotos reais (coleta própria) + expected/
├── artifacts/                     # model.keras, classes.json (gerados)
├── docs/
│   ├── evaluation/                # PNGs de resultado
│   └── superpowers/specs/         # este spec
└── tests/
```

## 12. Fora de escopo (YAGNI)

- Reconhecimento de sequência fim-a-fim (CRNN/CTC) — descartado por complexidade na sprint.
- Detecção da tabela por rede neural — usa-se OpenCV/heurística.
- Integração real com a core-api do Helfy — apenas o contrato JSON é compatível.
- App/UI — a demo é CLI + notebook.

## 13. Integrantes

Rafael Nascimento — RM553117; Luis Alberto — RM553507; Beatriz Rocha — RM553455;
Isabelle Torriceli — RM552806.
