from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest


SCRIPT_PATH = Path(__file__).resolve().parent / "benchmark_resoluciones.py"


# Se define una función para cargar el módulo del experimento 3 con stubs de las dependencias pesadas y del módulo compartido benchmark_modelos.
def load_module_with_stubs():
    """Carga el script del experimento 3 con dependencias simuladas para testear su logica."""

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
    fake_matplotlib.pyplot = fake_pyplot

    fake_torch = types.ModuleType("torch")

    class _Cuda:
        @staticmethod
        def is_available():
            return False

    fake_torch.cuda = _Cuda()

    fake_ultralytics = types.ModuleType("ultralytics")

    class FakeYOLO:
        def __init__(self, *args, **kwargs):
            self.args = args

        def val(self, *args, **kwargs):
            return types.SimpleNamespace(box=types.SimpleNamespace(map50=0.5))

    fake_ultralytics.YOLO = FakeYOLO

    fake_pandas = types.ModuleType("pandas")
    fake_pandas.DataFrame = object

    fake_benchmark_modelos = types.ModuleType("benchmark_modelos")
    fake_benchmark_modelos.log_execution_event = lambda *args, **kwargs: None
    fake_benchmark_modelos.resolve_models_arg = lambda models: models
    fake_benchmark_modelos.prepare_coco_subset = lambda **kwargs: Path("/tmp/dataset.yaml")
    fake_benchmark_modelos.measure_latency_fps = (
        lambda model, image_paths, imgsz, batch, device, warmup: (25.0, 40.0)
    )
    fake_benchmark_modelos.save_prediction_samples = lambda **kwargs: 1
    fake_benchmark_modelos.prepare_evaluation_dataset = (
        lambda **kwargs: (Path("/tmp/dataset.yaml"), [Path("/tmp/img1.jpg")], "coco")
    )
    fake_benchmark_modelos.write_execution_log = lambda output_dir, log_events: None

    original_modules = {}
    for name, module in {
        "matplotlib": fake_matplotlib,
        "matplotlib.pyplot": fake_pyplot,
        "pandas": fake_pandas,
        "torch": fake_torch,
        "ultralytics": fake_ultralytics,
        "benchmark_modelos": fake_benchmark_modelos,
    }.items():
        original_modules[name] = sys.modules.get(name)
        sys.modules[name] = module

    try:
        spec = importlib.util.spec_from_file_location("benchmark_resoluciones_under_test", SCRIPT_PATH)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.modules.pop("benchmark_resoluciones_under_test", None)
        for name, original in original_modules.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


@pytest.fixture
def experimento3_module():
    """Devuelve el modulo del experimento 3 cargado con stubs."""

    return load_module_with_stubs()


# Test para verificar que la función de resolución de resoluciones lee correctamente un archivo .txt con comentarios y líneas vacías.
def test_resolve_imgsz_arg_reads_txt_file(tmp_path, experimento3_module):
    """Lee correctamente una lista de resoluciones desde un fichero .txt."""

    imgsz_file = tmp_path / "resoluciones.txt"
    imgsz_file.write_text("# comentario\n320\n\n640\n", encoding="utf-8")

    result = experimento3_module.resolve_imgsz_arg([str(imgsz_file)])

    assert result == [320, 640]


# Test para verificar que la función de resolución de resoluciones convierte correctamente una lista directa de strings a enteros.
def test_resolve_imgsz_arg_parses_inline_values(experimento3_module):
    """Convierte correctamente una lista directa de resoluciones a enteros."""

    result = experimento3_module.resolve_imgsz_arg(["320", "480", "640"])

    assert result == [320, 480, 640]


# Test para verificar que parse_args resuelve modelos y resoluciones y acepta únicamente pesos PyTorch válidos.
def test_parse_args_accepts_pt_models_and_resolves_lists(monkeypatch, experimento3_module):
    """Parsea correctamente modelos .pt/.pth y resoluciones en línea de comandos."""

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_resoluciones.py",
            "--models",
            "yolov8n.pt",
            "custom.pth",
            "--imgsz",
            "320",
            "640",
            "--save-predictions",
            "--prediction-save-every",
            "5",
        ],
    )

    args = experimento3_module.parse_args()

    assert args.models == ["yolov8n.pt", "custom.pth"]
    assert args.imgsz == [320, 640]
    assert args.device == "cpu"
    assert args.save_predictions is True
    assert args.prediction_save_every == 5


# Test para verificar que parse_args rechaza modelos con extensiones no válidas, ya que este experimento solo admite .pt/.pth.
def test_parse_args_rejects_non_pt_models(monkeypatch, experimento3_module):
    """Lanza un error si se pasan modelos que no sean .pt/.pth."""

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_resoluciones.py",
            "--models",
            "yolov8n.onnx",
            "--imgsz",
            "640",
        ],
    )

    with pytest.raises(ValueError, match="solo admite modelos .pt/.pth"):
        experimento3_module.parse_args()


# Test para verificar que benchmark_model_at_resolution integra correctamente la validación y la medición de tiempos para construir el resultado final.
def test_benchmark_model_at_resolution_builds_result(monkeypatch, experimento3_module, tmp_path):
    """Construye un ResolutionBenchmarkResult con mAP, FPS y latencia."""

    class FakeYOLO:
        def __init__(self, weights):
            self.weights = weights

        def val(self, **kwargs):
            return types.SimpleNamespace(box=types.SimpleNamespace(map50=0.73))

    monkeypatch.setattr(experimento3_module, "YOLO", FakeYOLO)
    monkeypatch.setattr(experimento3_module, "measure_latency_fps", lambda *args: (12.5, 80.0))

    result = experimento3_module.benchmark_model_at_resolution(
        weights="/tmp/modelos/yolov8n.pt",
        imgsz=640,
        data_yaml=tmp_path / "dataset.yaml",
        image_paths=[tmp_path / "img1.jpg"],
        batch=1,
        device="cpu",
        warmup=2,
    )

    assert result.model == "yolov8n.pt"
    assert result.imgsz == 640
    assert result.map50 == 0.73
    assert result.fps == 80.0
    assert result.latency_ms == 12.5


# Test para verificar que save_results genera los ficheros básicos de salida y guarda los metadatos esperados.
def test_save_results_writes_summary_and_metadata(tmp_path, experimento3_module, monkeypatch):
    """Guarda correctamente el resumen TXT y los metadatos del experimento."""

    class FakeDataFrame:
        def __init__(self, rows):
            self.rows = rows

        def sort_values(self, *args, **kwargs):
            return self

        def to_csv(self, path, index=False):
            Path(path).write_text("model,imgsz,map50,fps,latency_ms\n", encoding="utf-8")

        def itertuples(self, index=False):
            for row in self.rows:
                yield types.SimpleNamespace(**row)

        def iterrows(self):
            for index, row in enumerate(self.rows):
                yield index, row

    monkeypatch.setattr(experimento3_module.pd, "DataFrame", FakeDataFrame)

    output_dir = tmp_path / "resultados"
    metadata = {"models": ["yolov8n.pt"], "imgsz": [320, 640], "device": "cpu"}
    results = [
        experimento3_module.ResolutionBenchmarkResult(
            model="yolov8n.pt",
            imgsz=320,
            map50=0.51,
            fps=45.0,
            latency_ms=22.2,
        )
    ]

    experimento3_module.save_results(results, output_dir, metadata)

    assert (output_dir / "resultados_experimento3.csv").exists()
    assert (output_dir / "resultados_experimento3.txt").exists()
    assert (output_dir / "metadata.json").exists()
    saved_metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
    assert saved_metadata["models"] == ["yolov8n.pt"]
    assert "yolov8n.pt\t320\t0.5100\t45.00\t22.20" in (
        output_dir / "resultados_experimento3.txt"
    ).read_text(encoding="utf-8")


# Test para verificar que main ejecuta el producto cruzado modelo x resolución y pasa todos los resultados a save_results.
def test_main_runs_all_model_resolution_combinations(tmp_path, experimento3_module, monkeypatch):
    """main debe evaluar todas las combinaciones modelo x resolucion."""

    captured = {}

    images_dir = tmp_path / "data" / "coco_subset_10" / "images" / "val2017"
    images_dir.mkdir(parents=True, exist_ok=True)
    (images_dir / "img1.jpg").write_text("fake", encoding="utf-8")

    monkeypatch.setattr(
        experimento3_module,
        "parse_args",
        lambda: types.SimpleNamespace(
            models=["a.pt", "b.pt"],
            imgsz=[320, 640],
            project_dir=tmp_path,
            data=None,
            subset_size=10,
            batch=1,
            warmup=2,
            device="cpu",
            jetson_mode="MAXN",
            jetson_clocks="si",
            run_name="test_run",
            download_coco=False,
            copy_images=False,
            overwrite_subset=False,
            save_predictions=False,
            prediction_save_every=1000,
        ),
    )
    monkeypatch.setattr(
        experimento3_module,
        "prepare_evaluation_dataset",
        lambda **kwargs: (tmp_path / "dataset.yaml", [images_dir / "img1.jpg"], "coco"),
    )

    def fake_benchmark_model_at_resolution(**kwargs):
        return experimento3_module.ResolutionBenchmarkResult(
            model=Path(kwargs["weights"]).name,
            imgsz=kwargs["imgsz"],
            map50=0.5,
            fps=20.0,
            latency_ms=50.0,
        )

    monkeypatch.setattr(
        experimento3_module,
        "benchmark_model_at_resolution",
        fake_benchmark_model_at_resolution,
    )

    def fake_save_results(results, output_dir, metadata):
        captured["results"] = results
        captured["output_dir"] = output_dir
        captured["metadata"] = metadata

    monkeypatch.setattr(experimento3_module, "save_results", fake_save_results)

    experimento3_module.main()

    assert len(captured["results"]) == 4
    assert {(result.model, result.imgsz) for result in captured["results"]} == {
        ("a.pt", 320),
        ("a.pt", 640),
        ("b.pt", 320),
        ("b.pt", 640),
    }
    assert captured["metadata"]["models"] == ["a.pt", "b.pt"]
    assert captured["metadata"]["imgsz"] == [320, 640]
