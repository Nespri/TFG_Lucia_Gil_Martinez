from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest


SCRIPT_PATH = Path(__file__).resolve().parent / "benchmark_modelos.py"


def load_module_with_stubs():
    """Carga el script base con dependencias pesadas simuladas."""

    fake_matplotlib = types.ModuleType("matplotlib")
    fake_pyplot = types.ModuleType("matplotlib.pyplot")
    fake_pyplot.figure = lambda *args, **kwargs: None
    fake_pyplot.scatter = lambda *args, **kwargs: None
    fake_pyplot.annotate = lambda *args, **kwargs: None
    fake_pyplot.xlabel = lambda *args, **kwargs: None
    fake_pyplot.ylabel = lambda *args, **kwargs: None
    fake_pyplot.title = lambda *args, **kwargs: None
    fake_pyplot.grid = lambda *args, **kwargs: None
    fake_pyplot.tight_layout = lambda *args, **kwargs: None
    fake_pyplot.savefig = lambda *args, **kwargs: None
    fake_pyplot.imsave = lambda path, image: Path(path).write_text("fake image", encoding="utf-8")
    fake_matplotlib.pyplot = fake_pyplot

    fake_pandas = types.ModuleType("pandas")
    fake_pandas.DataFrame = object

    fake_torch = types.ModuleType("torch")

    class _Cuda:
        @staticmethod
        def is_available():
            return False

        @staticmethod
        def get_device_name(index):
            return "fake-gpu"

        @staticmethod
        def synchronize():
            return None

    fake_torch.cuda = _Cuda()

    fake_yaml = types.ModuleType("yaml")
    fake_yaml.safe_load = lambda text: {}

    fake_tqdm = types.ModuleType("tqdm")
    fake_tqdm.tqdm = lambda iterable=None, **kwargs: iterable if iterable is not None else []

    fake_ultralytics = types.ModuleType("ultralytics")

    class FakeYOLO:
        def __init__(self, *args, **kwargs):
            self.args = args

    fake_ultralytics.YOLO = FakeYOLO

    original_modules = {}
    for name, module in {
        "matplotlib": fake_matplotlib,
        "matplotlib.pyplot": fake_pyplot,
        "pandas": fake_pandas,
        "torch": fake_torch,
        "yaml": fake_yaml,
        "tqdm": fake_tqdm,
        "ultralytics": fake_ultralytics,
    }.items():
        original_modules[name] = sys.modules.get(name)
        sys.modules[name] = module

    try:
        spec = importlib.util.spec_from_file_location("benchmark_modelos_under_test", SCRIPT_PATH)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.modules.pop("benchmark_modelos_under_test", None)
        for name, original in original_modules.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


@pytest.fixture
def benchmark_module():
    """Devuelve el módulo base cargado con stubs."""

    return load_module_with_stubs()


def test_resolve_models_arg_reads_txt_file(tmp_path, benchmark_module):
    """Lee correctamente una lista de modelos desde un fichero .txt."""

    models_file = tmp_path / "modelos.txt"
    models_file.write_text("# comentario\nyolov8n.pt\n\nyolov8s.pt\n", encoding="utf-8")

    result = benchmark_module.resolve_models_arg([str(models_file)])

    assert result == ["yolov8n.pt", "yolov8s.pt"]


def test_parse_args_rejects_invalid_prediction_save_every(monkeypatch, benchmark_module):
    """Falla si prediction_save_every es menor que 1."""

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_modelos.py",
            "--prediction-save-every",
            "0",
        ],
    )

    with pytest.raises(SystemExit):
        benchmark_module.parse_args()


def test_prepare_evaluation_dataset_uses_custom_yaml(monkeypatch, tmp_path, benchmark_module):
    """Con --data debe usar el dataset personalizado y no preparar COCO."""

    data_yaml = tmp_path / "dataset.yaml"
    data_yaml.write_text("path: .\nval: images/val\nnames:\n  0: drone\n", encoding="utf-8")
    image_paths = [tmp_path / "img1.jpg", tmp_path / "img2.jpg"]

    warned = {}
    monkeypatch.setattr(
        benchmark_module,
        "warn_if_using_custom_dataset",
        lambda *args: warned.setdefault("called", True),
    )
    monkeypatch.setattr(
        benchmark_module,
        "collect_validation_image_paths",
        lambda path: image_paths,
    )
    monkeypatch.setattr(
        benchmark_module,
        "prepare_coco_subset",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("No debe prepararse COCO al usar --data")),
    )

    result_yaml, result_images, dataset_mode = benchmark_module.prepare_evaluation_dataset(
        raw_dir=tmp_path / "raw",
        dataset_dir=tmp_path / "subset",
        subset_size=10,
        download=False,
        copy_images=False,
        overwrite=False,
        data_yaml_arg=data_yaml,
    )

    assert warned["called"] is True
    assert result_yaml == data_yaml.resolve()
    assert result_images == image_paths
    assert dataset_mode == "custom"


def test_benchmark_model_builds_result(monkeypatch, benchmark_module, tmp_path):
    """Construye el BenchmarkResult con mAP, FPS y latencia esperados."""

    class FakeYOLO:
        def __init__(self, weights):
            self.weights = weights

        def val(self, **kwargs):
            return types.SimpleNamespace(box=types.SimpleNamespace(map50=0.73))

    monkeypatch.setattr(benchmark_module, "YOLO", FakeYOLO)
    monkeypatch.setattr(benchmark_module, "measure_latency_fps", lambda *args: (12.5, 80.0))

    result = benchmark_module.benchmark_model(
        weights="/tmp/modelos/yolov8n.pt",
        data_yaml=tmp_path / "dataset.yaml",
        image_paths=[tmp_path / "img1.jpg"],
        imgsz=640,
        batch=1,
        device="cpu",
        warmup=2,
    )

    assert result.model == "yolov8n"
    assert result.map50 == 0.73
    assert result.fps == 80.0
    assert result.latency_ms == 12.5


def test_save_prediction_samples_writes_outputs(monkeypatch, tmp_path, benchmark_module):
    """Guarda imagen anotada y TXT de predicción para el script base."""

    class FakeTensor:
        def __init__(self, values):
            self.values = values

        def cpu(self):
            return self

        def tolist(self):
            return self.values

    class FakeBoxes:
        def __init__(self):
            self.xywhn = FakeTensor([[0.5, 0.5, 0.2, 0.2]])
            self.cls = FakeTensor([0])
            self.conf = FakeTensor([0.87])

        def __len__(self):
            return 1

    class FakeResult:
        def __init__(self):
            self.boxes = FakeBoxes()

        def plot(self):
            return [[0, 0], [0, 0]]

    class FakeYOLO:
        def __init__(self, weights):
            self.weights = weights

        def predict(self, *args, **kwargs):
            return [FakeResult()]

    monkeypatch.setattr(benchmark_module, "YOLO", FakeYOLO)

    image_path = tmp_path / "frame_0001.jpg"
    image_path.write_text("fake", encoding="utf-8")

    saved_count = benchmark_module.save_prediction_samples(
        weights="/tmp/yolov8n.pt",
        image_paths=[image_path],
        imgsz=640,
        device="cpu",
        sample_every=1,
        output_dir=tmp_path / "resultados",
    )

    assert saved_count == 1
    prediction_dir = tmp_path / "resultados" / "predicciones" / "yolov8n_pt"
    assert (prediction_dir / "0001_frame_0001.jpg").exists()
    txt_path = prediction_dir / "0001_frame_0001.txt"
    assert txt_path.exists()
    assert txt_path.read_text(encoding="utf-8").strip() == "0 0.500000 0.500000 0.200000 0.200000 0.870000"


def test_main_runs_models_and_collects_prediction_samples(tmp_path, benchmark_module, monkeypatch):
    """main debe evaluar modelos, guardar resultados y registrar prediction samples."""

    captured = {}

    args = types.SimpleNamespace(
        models=["a.pt", "b.pt"],
        data=None,
        project_dir=tmp_path,
        subset_size=10,
        imgsz=640,
        batch=1,
        warmup=2,
        device="cpu",
        run_name="test_run",
        jetson_mode="MAXN",
        jetson_clocks="si",
        download_coco=False,
        copy_images=False,
        overwrite_subset=False,
        save_predictions=True,
        prediction_save_every=5,
    )

    monkeypatch.setattr(benchmark_module, "parse_args", lambda: args)
    monkeypatch.setattr(benchmark_module, "print_runtime_diagnostics", lambda device: None)
    monkeypatch.setattr(
        benchmark_module,
        "prepare_evaluation_dataset",
        lambda **kwargs: (tmp_path / "dataset.yaml", [tmp_path / "img1.jpg"], "custom"),
    )

    def fake_benchmark_model(**kwargs):
        if kwargs["weights"] == "a.pt":
            return benchmark_module.BenchmarkResult(model="a", map50=0.5, fps=20.0, latency_ms=50.0)
        return benchmark_module.BenchmarkResult(model="b", map50=0.6, fps=25.0, latency_ms=40.0)

    monkeypatch.setattr(benchmark_module, "benchmark_model", fake_benchmark_model)
    monkeypatch.setattr(
        benchmark_module,
        "save_prediction_samples",
        lambda **kwargs: 1 if kwargs["weights"] == "a.pt" else 2,
    )

    def fake_save_results(results, output_dir, metadata):
        captured["results"] = results
        captured["output_dir"] = output_dir
        captured["metadata"] = metadata

    monkeypatch.setattr(benchmark_module, "save_results", fake_save_results)
    monkeypatch.setattr(
        benchmark_module,
        "write_execution_log",
        lambda output_dir, log_events: captured.setdefault("log_events", log_events),
    )

    benchmark_module.main()

    assert len(captured["results"]) == 2
    assert [result.model for result in captured["results"]] == ["a", "b"]
    assert captured["metadata"]["dataset_mode"] == "custom"
    assert captured["metadata"]["data_yaml_used"] == str(tmp_path / "dataset.yaml")
    assert captured["metadata"]["prediction_samples_saved"] == {"a.pt": 1, "b.pt": 2}
    assert captured["output_dir"] == tmp_path.parent / "resultados" / "benchmark" / "test_run"
    assert any(event["event"] == "run_started" for event in captured["log_events"])
    assert any(event["event"] == "results_saved" for event in captured["log_events"])
    assert any(event["event"] == "run_finished" for event in captured["log_events"])
