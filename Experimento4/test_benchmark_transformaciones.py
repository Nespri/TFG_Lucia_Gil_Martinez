from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
from PIL import Image


SCRIPT_PATH = Path(__file__).resolve().parent / "benchmark_transformaciones.py"


def load_module_with_stubs():
    """Carga el script de transformaciones con dependencias pesadas simuladas."""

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
        def synchronize():
            return None

    fake_torch.cuda = _Cuda()

    fake_ultralytics = types.ModuleType("ultralytics")

    class FakeYOLO:
        def __init__(self, *args, **kwargs):
            self.args = args

    fake_ultralytics.YOLO = FakeYOLO

    fake_benchmark_modelos = types.ModuleType("benchmark_modelos")
    fake_benchmark_modelos.collect_validation_image_paths = lambda data_yaml: [Path("/tmp/img1.jpg")]
    fake_benchmark_modelos.load_dataset_yaml = lambda path: {}
    fake_benchmark_modelos.log_execution_event = lambda *args, **kwargs: None
    fake_benchmark_modelos.prepare_evaluation_dataset = (
        lambda **kwargs: (Path("/tmp/dataset.yaml"), [Path("/tmp/img1.jpg")], "coco")
    )
    fake_benchmark_modelos.resolve_dataset_entry_paths = lambda dataset_yaml, key: []
    fake_benchmark_modelos.save_prediction_samples = lambda **kwargs: 0
    fake_benchmark_modelos.slugify = lambda value: str(value).lower().replace(" ", "_")
    fake_benchmark_modelos.sync_if_cuda = lambda device: None
    fake_benchmark_modelos.write_execution_log = lambda output_dir, log_events: None

    fake_benchmark_modelos_expanded = types.ModuleType("benchmark_modelos_expanded")
    fake_benchmark_modelos_expanded.resolve_requested_model_paths = lambda **kwargs: ["/tmp/yolov8n.pt"]

    fake_transformations = types.ModuleType("transformations")
    fake_transformations.apply_color_transform = lambda image, mode: image
    fake_transformations.rotate_image = lambda image, degrees: image
    fake_transformations.rotate_yolo_labels = lambda labels, degrees: labels

    original_modules = {}
    for name, module in {
        "matplotlib": fake_matplotlib,
        "matplotlib.pyplot": fake_pyplot,
        "pandas": fake_pandas,
        "torch": fake_torch,
        "ultralytics": fake_ultralytics,
        "benchmark_modelos": fake_benchmark_modelos,
        "benchmark_modelos_expanded": fake_benchmark_modelos_expanded,
        "transformations": fake_transformations,
    }.items():
        original_modules[name] = sys.modules.get(name)
        sys.modules[name] = module

    try:
        spec = importlib.util.spec_from_file_location("benchmark_transformaciones_under_test", SCRIPT_PATH)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.modules.pop("benchmark_transformaciones_under_test", None)
        for name, original in original_modules.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


@pytest.fixture
def transform_module():
    """Devuelve el módulo de transformaciones cargado con stubs."""

    return load_module_with_stubs()


def test_parse_args_ignores_rotate_degrees_when_rotation_is_disabled(monkeypatch, transform_module):
    """Si no se activa la rotación, rotate_degrees debe ignorarse en vez de fallar."""

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_transformaciones.py",
            "--model",
            "yolov8n.pt",
            "--rotate-degrees",
            "15",
            "--color-transform",
            "grayscale",
        ],
    )

    args = transform_module.parse_args()

    assert args.enable_rotate is False
    assert args.rotate_degrees is None
    assert args.color_transform == "grayscale"


def test_parse_args_requires_rotate_degrees_when_rotation_is_enabled(monkeypatch, transform_module):
    """Si se activa la rotación, debe exigirse el valor de rotate_degrees."""

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_transformaciones.py",
            "--model",
            "yolov8n.pt",
            "--enable-rotate",
        ],
    )

    with pytest.raises(SystemExit):
        transform_module.parse_args()


def test_build_conditions_includes_original_and_transformed(transform_module):
    """Construye original y transformado cuando hay transformaciones activas."""

    args = types.SimpleNamespace(enable_rotate=True, rotate_degrees=15.0, color_transform="blue_tint")

    result = transform_module.build_conditions(args)

    assert [condition.name for condition in result] == ["original", "transformado"]
    assert result[0].rotate_degrees is None
    assert result[0].color_transform == "none"
    assert result[1].rotate_degrees == 15.0
    assert result[1].color_transform == "blue_tint"


def test_compute_map50_returns_one_for_perfect_prediction(transform_module):
    """Devuelve mAP@0.5=1.0 cuando la predicción coincide exactamente con el ground truth."""

    predictions_by_image = {
        "img1": [(0, 0.95, [10.0, 10.0, 30.0, 30.0])],
    }
    gt_by_image = {
        "img1": [(0, [10.0, 10.0, 30.0, 30.0])],
    }

    result = transform_module.compute_map50(predictions_by_image, gt_by_image)

    assert result == pytest.approx(1.0)


def test_benchmark_condition_builds_result(monkeypatch, transform_module):
    """Construye el resultado final combinando mAP, FPS y latencia de una condición."""

    class FakeYOLO:
        def __init__(self, weights):
            self.weights = weights

    monkeypatch.setattr(transform_module, "YOLO", FakeYOLO)
    monkeypatch.setattr(transform_module, "evaluate_condition", lambda *args: 0.41)
    monkeypatch.setattr(transform_module, "measure_condition_latency_fps", lambda *args: (23.5, 31.0))

    condition = transform_module.ConditionSpec(name="transformado", rotate_degrees=15.0, color_transform="grayscale")
    result = transform_module.benchmark_condition(
        weights="/tmp/yolov8n.onnx",
        condition=condition,
        image_paths=[Path("/tmp/img1.jpg")],
        imgsz=640,
        batch=1,
        device="cpu",
        warmup=2,
    )

    assert result.condition == "transformado"
    assert result.transformations == "rotate_15_grayscale"
    assert result.map50 == 0.41
    assert result.fps == 31.0
    assert result.latency_ms == 23.5


def test_save_condition_prediction_samples_writes_outputs(monkeypatch, tmp_path, transform_module):
    """Guarda la imagen anotada y el TXT de predicciones para una condición."""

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

    monkeypatch.setattr(transform_module, "YOLO", FakeYOLO)
    monkeypatch.setattr(
        transform_module,
        "load_image_and_labels",
        lambda image_path: (Image.new("RGB", (20, 20), color="white"), [(0, 0.5, 0.5, 0.2, 0.2)]),
    )
    monkeypatch.setattr(transform_module, "apply_condition", lambda image, labels, condition: (image, labels))

    condition = transform_module.ConditionSpec(name="transformado", rotate_degrees=None, color_transform="grayscale")
    image_path = tmp_path / "frame_0001.jpg"
    image_path.write_text("fake", encoding="utf-8")

    saved_count = transform_module.save_condition_prediction_samples(
        weights="/tmp/yolov8n.pt",
        image_paths=[image_path],
        condition=condition,
        imgsz=640,
        device="cpu",
        sample_every=1,
        output_dir=tmp_path / "resultados",
    )

    assert saved_count == 1
    prediction_dir = tmp_path / "resultados" / "predicciones" / "transformado" / "yolov8n.pt"
    assert (prediction_dir / "0001_frame_0001.jpg").exists()
    txt_path = prediction_dir / "0001_frame_0001.txt"
    assert txt_path.exists()
    assert txt_path.read_text(encoding="utf-8").strip() == "0 0.500000 0.500000 0.200000 0.200000 0.870000"


def test_main_runs_all_conditions_and_collects_prediction_samples(tmp_path, transform_module, monkeypatch):
    """main debe evaluar original y transformado, guardar resultados y registrar prediction samples."""

    captured = {}

    args = types.SimpleNamespace(
        model="yolov8n.pt",
        data=None,
        project_dir=tmp_path,
        export_output_dir=None,
        subset_size=10,
        imgsz=640,
        batch=1,
        warmup=2,
        device="cpu",
        run_name="test_transform_run",
        jetson_mode="MAXN",
        jetson_clocks="si",
        download_coco=False,
        copy_images=False,
        overwrite_subset=False,
        export_precision="fp16",
        save_predictions=True,
        prediction_save_every=3,
        enable_rotate=True,
        rotate_degrees=15.0,
        color_transform="grayscale",
    )

    original_condition = transform_module.ConditionSpec(name="original", rotate_degrees=None, color_transform="none")
    transformed_condition = transform_module.ConditionSpec(
        name="transformado", rotate_degrees=15.0, color_transform="grayscale"
    )

    monkeypatch.setattr(transform_module, "parse_args", lambda: args)
    monkeypatch.setattr(
        transform_module,
        "prepare_evaluation_dataset",
        lambda **kwargs: (
            tmp_path / "dataset.yaml",
            [tmp_path / "img1.jpg", tmp_path / "img2.jpg"],
            "custom",
        ),
    )
    monkeypatch.setattr(
        transform_module,
        "resolve_requested_model_paths",
        lambda **kwargs: ["/tmp/exportado/yolov8n.onnx"],
    )
    monkeypatch.setattr(transform_module, "build_conditions", lambda parsed_args: [original_condition, transformed_condition])

    def fake_benchmark_condition(**kwargs):
        condition = kwargs["condition"]
        if condition.name == "original":
            return transform_module.TransformBenchmarkResult(
                condition="original",
                transformations="original",
                map50=0.52,
                fps=40.0,
                latency_ms=25.0,
            )
        return transform_module.TransformBenchmarkResult(
            condition="transformado",
            transformations="rotate_15_grayscale",
            map50=0.31,
            fps=35.0,
            latency_ms=28.0,
        )

    monkeypatch.setattr(transform_module, "benchmark_condition", fake_benchmark_condition)

    saved_counts = {"original": 1, "transformado": 2}
    monkeypatch.setattr(
        transform_module,
        "save_condition_prediction_samples",
        lambda **kwargs: saved_counts[kwargs["condition"].name],
    )

    def fake_save_results(results, output_dir, metadata):
        captured["results"] = results
        captured["output_dir"] = output_dir
        captured["metadata"] = metadata

    monkeypatch.setattr(transform_module, "save_results", fake_save_results)
    monkeypatch.setattr(
        transform_module,
        "log_execution_event",
        lambda log_events, level, event, message, **extra: log_events.append(
            {"level": level, "event": event, "message": message, **extra}
        ),
    )
    monkeypatch.setattr(transform_module, "write_execution_log", lambda output_dir, log_events: captured.setdefault("log_events", log_events))

    transform_module.main()

    assert len(captured["results"]) == 2
    assert [result.condition for result in captured["results"]] == ["original", "transformado"]
    assert captured["metadata"]["model"] == "/tmp/exportado/yolov8n.onnx"
    assert captured["metadata"]["model_requested"] == "yolov8n.pt"
    assert captured["metadata"]["dataset_mode"] == "custom"
    assert captured["metadata"]["save_predictions"] is True
    assert captured["metadata"]["prediction_save_every"] == 3
    assert captured["metadata"]["prediction_samples_saved"] == {"original": 1, "transformado": 2}
    assert captured["metadata"]["failed_models"] == []
    assert captured["metadata"]["conditions"] == [
        {"name": "original", "rotate_degrees": None, "color_transform": "none"},
        {"name": "transformado", "rotate_degrees": 15.0, "color_transform": "grayscale"},
    ]
    assert captured["output_dir"] == tmp_path.parent / "resultados" / "transform" / "test_transform_run"
    assert any(event["event"] == "run_started" for event in captured["log_events"])
    assert any(event["event"] == "results_saved" for event in captured["log_events"])
    assert any(event["event"] == "run_finished" for event in captured["log_events"])
