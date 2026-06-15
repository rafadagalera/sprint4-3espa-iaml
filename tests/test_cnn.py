from nutri_vision.model.cnn import build_model


def test_build_model_output_shape():
    model = build_model(n_classes=15)
    assert model.input_shape == (None, 28, 28, 1)
    assert model.output_shape == (None, 15)


def test_build_model_compilado():
    model = build_model(n_classes=15)
    assert model.optimizer is not None  # compilado
