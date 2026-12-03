import tasks


def test_cnn_has_required_architecture():
    model = tasks.CNN()

    assert model.input_shape == (None, 180, 180, 3)
    conv_layers = [
        layer for layer in model.layers if isinstance(layer, tasks.Conv2D)
    ]
    assert [layer.filters for layer in conv_layers] == [128, 256, 512]
    assert all(layer.kernel_size == (3, 3) for layer in conv_layers)
    assert all(layer.strides == (2, 2) for layer in conv_layers)
    assert all(layer.padding == "same" for layer in conv_layers)
    assert all(layer.activation.__name__ == "relu" for layer in conv_layers)
    assert sum(
        isinstance(layer, tasks.BatchNormalization)
        for layer in model.layers) == 3
    pool_layers = [
        layer for layer in model.layers
        if isinstance(layer, tasks.MaxPooling2D)
    ]
    assert len(pool_layers) == 3
    assert all(layer.pool_size == (3, 3) for layer in pool_layers)
    assert all(layer.strides == (2, 2) for layer in pool_layers)
    assert isinstance(model.layers[-3], tasks.Dense)
    assert model.layers[-3].units == 1024
    assert model.layers[-2].rate == 0.3
    assert model.layers[-1].units == 2
    assert model.layers[-1].activation.__name__ == "softmax"


def test_train_uses_dataset_model_and_required_fit_options(monkeypatch):
    train_data, val_data, test_data = object(), object(), object()
    requested_batch_sizes = []

    def fake_train_dataset(batch_size):
        requested_batch_sizes.append(batch_size)
        return train_data, val_data, test_data

    monkeypatch.setattr(tasks, "train_dataset", fake_train_dataset)

    class FakeModel:

        def __init__(self):
            self.compile_options = None
            self.fit_options = None
            self.evaluate_options = None

        def compile(self, **kwargs):
            self.compile_options = kwargs

        def summary(self):
            pass

        def fit(self, data, **kwargs):
            self.fit_options = (data, kwargs)

        def evaluate(self, data, **kwargs):
            self.evaluate_options = (data, kwargs)
            return 0.2, 0.8

    model = FakeModel()
    monkeypatch.setattr(tasks, "CNN", lambda: model)

    result_model, result_test_data = tasks.train(batch_size=7, epochs=3)

    assert (result_model, result_test_data) == (model, test_data)
    assert requested_batch_sizes == [7]
    assert model.compile_options == {
        "optimizer": "adam",
        "loss": "categorical_crossentropy",
        "metrics": ["accuracy"],
    }
    fit_data, fit_options = model.fit_options
    assert fit_data is train_data
    assert fit_options["validation_data"] is val_data
    assert fit_options["epochs"] == 3
    assert isinstance(fit_options["callbacks"][0], tasks.IntervalLogger)
    assert fit_options["verbose"] == 0
    assert model.evaluate_options == (test_data, {"verbose": 0})
