from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest


SCRIPT_PATH = Path(__file__).resolve().parent / "benchmark_modelos_expanded.py"


# Se define una función para cargar el módulo del benchmark con stubs de las dependencias pesadas.
def load_module_with_stubs():
    """Carga el script con dependencias pesadas simuladas para testear su logica."""

    # Se crean modulos falsos para evitar dependencias reales durante los tests.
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

    fake_tqdm = types.ModuleType("tqdm")
    fake_tqdm.tqdm = lambda iterable=None, **kwargs: iterable if iterable is not None else []

    fake_ultralytics = types.ModuleType("ultralytics")

    class FakeYOLO:
        def __init__(self, *args, **kwargs):
            self.args = args

    fake_ultralytics.YOLO = FakeYOLO

    fake_benchmark_modelos = types.ModuleType("benchmark_modelos")
    fake_benchmark_modelos.collect_validation_image_paths = lambda data_yaml: [Path("/tmp/img1.jpg")]
    fake_benchmark_modelos.log_execution_event = lambda *args, **kwargs: None
    fake_benchmark_modelos.save_prediction_samples = lambda **kwargs: 0
    fake_benchmark_modelos.write_execution_log = lambda output_dir, log_events: None
    fake_benchmark_modelos.warn_if_using_custom_dataset = lambda **kwargs: None

    original_modules = {}
    for name, module in {
        "matplotlib": fake_matplotlib,
        "matplotlib.pyplot": fake_pyplot,
        "pandas": fake_pandas,
        "torch": fake_torch,
        "tqdm": fake_tqdm,
        "ultralytics": fake_ultralytics,
        "benchmark_modelos": fake_benchmark_modelos,
    }.items():
        original_modules[name] = sys.modules.get(name)
        sys.modules[name] = module

    try:
        spec = importlib.util.spec_from_file_location("benchmark_modelos_expanded_under_test", SCRIPT_PATH)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        # Se registra el modulo antes de ejecutarlo para que dataclass y otras
        # utilidades que inspeccionan sys.modules lo encuentren correctamente.
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.modules.pop("benchmark_modelos_expanded_under_test", None)
        for name, original in original_modules.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


@pytest.fixture
def expanded_module():
    """Devuelve el modulo del benchmark cargado con stubs."""

    return load_module_with_stubs()



# Test para verificar que la función de resolución de modelos lee correctamente un archivo .txt con comentarios y líneas vacías.
def test_resolve_models_arg_reads_txt_file(tmp_path, expanded_module):
    """Lee correctamente una lista de modelos desde un fichero .txt."""

    models_file = tmp_path / "modelos.txt"
    models_file.write_text("# comentario\nyolov8n.pt\n\nyolov8n.onnx\n", encoding="utf-8")

    result = expanded_module.resolve_models_arg([str(models_file)])

    assert result == ["yolov8n.pt", "yolov8n.onnx"]



# Test para verificar que la función de construcción de rutas de exportación gestionada para OpenVINO resuelve correctamente a una carpeta en lugar de un archivo XML específico.
def test_build_managed_export_path_uses_openvino_directory(expanded_module, tmp_path):
    """OpenVINO debe resolverse como carpeta exportada, no como XML aislado."""

    result = expanded_module.build_managed_export_path(
        output_dir=tmp_path,
        export_format="openvino",
        precision="fp16",
        requested_model=Path("yolov8n.xml"),
    )

    assert result == (tmp_path / "openvino" / "fp16" / "yolov8n_openvino_model").resolve()



# Test para verificar que la función de búsqueda de modelo PyTorch prefiere un archivo .pt con nombre compatible al buscar un modelo fuente para exportar.
def test_find_source_pytorch_model_prefers_matching_pt_file(tmp_path, expanded_module):
    """Encuentra el .pt base con nombre compatible para exportar un artefacto."""

    source_model = tmp_path / "yolov8n.pt"
    source_model.write_text("fake weights", encoding="utf-8")

    result = expanded_module.find_source_pytorch_model(
        requested_model=tmp_path / "yolov8n.onnx",
        project_dir=tmp_path,
    )

    assert result == source_model.resolve()



# Test para verificar que la función de búsqueda de modelo PyTorch elimina sufijos de precisión al buscar un modelo fuente, permitiendo encontrar el modelo base incluso si se solicita con un sufijo de precisión.
def test_find_source_pytorch_model_removes_precision_suffix(tmp_path, expanded_module):
    """Si el artefacto pedido lleva sufijo de precision, busca el modelo base sin ese sufijo."""

    source_model = tmp_path / "yolov8n.pt"
    source_model.write_text("fake weights", encoding="utf-8")

    result = expanded_module.find_source_pytorch_model(
        requested_model=tmp_path / "yolov8n_fp16.onnx",
        project_dir=tmp_path,
    )

    assert result == source_model.resolve()


# Test para verificar que, si no hay un .pt local, se deduce un alias descargable de Ultralytics a partir del artefacto pedido.
def test_resolve_source_pytorch_model_falls_back_to_ultralytics_alias(tmp_path, expanded_module, monkeypatch):
    """Si no hay .pt local, deduce el alias .pt descargable de Ultralytics."""

    monkeypatch.chdir(tmp_path)

    result = expanded_module.resolve_source_pytorch_model(
        requested_model=tmp_path / "yolov8n.onnx",
        project_dir=tmp_path,
    )

    assert result == "yolov8n.pt"



# Test para verificar que la función de resolución de rutas de modelos solicitados utiliza una exportación gestionada existente si existes, evitando reexportar el modelo.
def test_resolve_requested_model_paths_uses_existing_managed_export(tmp_path, expanded_module):
    """Si la exportacion gestionada ya existe, se usa sin reexportar."""

    managed_export = tmp_path / "exports" / "onnx" / "fp16" / "yolov8n.onnx"
    managed_export.parent.mkdir(parents=True, exist_ok=True)
    managed_export.write_text("fake onnx", encoding="utf-8")

    result = expanded_module.resolve_requested_model_paths(
        models=["yolov8n.onnx"],
        project_dir=tmp_path,
        output_dir=tmp_path / "exports",
        requested_precision="fp16",
        imgsz=640,
        device="cpu",
        data_yaml=tmp_path / "dataset.yaml",
    )

    assert result == [str(managed_export.resolve())]



# Test para verificar que la función de resolución de rutas de modelos solicitados llama a la función de exportación automática si falta un artefacto exportable, pasando los argumentos correctos.
def test_resolve_requested_model_paths_exports_missing_artifact(tmp_path, expanded_module, monkeypatch):
    """Si falta un artefacto exportable, llama a la exportacion automatica."""

    calls = {}

    # Se simula la función de exportación para capturar los argumentos con los que se llama.
    def fake_export_missing_model_artifact(**kwargs):
        calls.update(kwargs)
        return "/tmp/exportado/yolov8n.onnx"

    monkeypatch.setattr(expanded_module, "export_missing_model_artifact", fake_export_missing_model_artifact)

    result = expanded_module.resolve_requested_model_paths(
        models=["yolov8n.onnx"],
        project_dir=tmp_path,
        output_dir=tmp_path / "exports",
        requested_precision="fp16",
        imgsz=640,
        device="cpu",
        data_yaml=tmp_path / "dataset.yaml",
    )

    assert result == ["/tmp/exportado/yolov8n.onnx"]
    assert calls["requested_model_name"] == "yolov8n.onnx"
    assert calls["requested_precision"] == "fp16"


# Test para verificar que, si no se puede resolver ni exportar un artefacto pedido, el modelo se omite y se registra como fallido sin romper la ejecución.
def test_resolve_requested_model_paths_skips_unresolvable_exportable_model(tmp_path, expanded_module, monkeypatch):
    """Si no se puede exportar un modelo pedido, se omite y se registra el fallo."""

    failed_models = []

    def fake_export_missing_model_artifact(**kwargs):
        raise FileNotFoundError("ni local ni descargable")

    monkeypatch.setattr(expanded_module, "export_missing_model_artifact", fake_export_missing_model_artifact)

    result = expanded_module.resolve_requested_model_paths(
        models=["yolov8n.onnx"],
        project_dir=tmp_path,
        output_dir=tmp_path / "exports",
        requested_precision=None,
        imgsz=640,
        device="cpu",
        data_yaml=tmp_path / "dataset.yaml",
        failed_models=failed_models,
    )

    assert result == []
    assert failed_models == [{"model": "yolov8n.onnx", "error": "ni local ni descargable"}]



# Test para verificar que la función de resolución de rutas de modelos solicitados deja sin cambios un nombre de modelo no exportable y que no existe, permitiendo que Ultralytics lo maneje como un modelo predefinido.
def test_resolve_requested_model_paths_keeps_non_exportable_model_name(tmp_path, expanded_module):
    """Si un modelo no es exportable y no existe, se deja tal cual para Ultralytics."""

    result = expanded_module.resolve_requested_model_paths(
        models=["yolov8n"],
        project_dir=tmp_path,
        output_dir=tmp_path / "exports",
        requested_precision=None,
        imgsz=640,
        device="cpu",
        data_yaml=tmp_path / "dataset.yaml",
    )

    assert result == ["yolov8n"]



# Test para verificar que la resolución de la precisión de exportación devuelve fp32 por defecto cuando no se especifica ninguna precisión.
def test_resolve_export_precision_defaults_to_fp32(expanded_module):
    """Si no se indica precision, la exportacion usa fp32 por defecto."""

    assert expanded_module.resolve_export_precision(None) == "fp32"
    assert expanded_module.resolve_export_precision("fp16") == "fp16"



# Test para verificar que la función de construcción de metadatos incluye la información clave de la ejecución, incluyendo precisión de exportación y contexto de Jetson.
def test_build_metadata_includes_export_precision_and_jetson_fields(expanded_module):
    """Los metadatos deben reflejar la configuracion de la ejecucion."""

    args = types.SimpleNamespace(
        models=["yolov8n.onnx"],
        export_precision="fp16",
        data=None,
        subset_size=100,
        imgsz=640,
        batch=1,
        warmup=20,
        save_predictions=False,
        prediction_save_every=1000,
        device="cpu",
        jetson_mode="MAXN",
        jetson_clocks="si",
    )

    metadata = expanded_module.build_metadata(args)

    assert metadata["models"] == ["yolov8n.onnx"]
    assert metadata["export_precision"] == "fp16"
    assert metadata["subset_size"] == 100
    assert metadata["device_requested"] == "cpu"
    assert metadata["jetson_mode"] == "MAXN"
    assert metadata["jetson_clocks"] == "si"



# Test para verificar que save_results no falla cuando no hay resultados válidos y que crea los ficheros mínimos de salida para diagnosticar la ejecución.
def test_save_results_handles_empty_results(tmp_path, expanded_module):
    """Si no hay resultados, el script debe dejar trazas utiles y no romper."""

    output_dir = tmp_path / "resultados"
    metadata = {"models": ["fallido.onnx"], "failed_models": [{"model": "fallido.onnx", "error": "boom"}]}

    expanded_module.save_results([], output_dir, metadata)

    txt_path = output_dir / "resultados_benchmark.txt"
    metadata_path = output_dir / "metadata.json"

    assert txt_path.exists()
    assert metadata_path.exists()
    assert "No se obtuvo ningun resultado valido." in txt_path.read_text(encoding="utf-8")



# Test para verificar que main registra los modelos fallidos en metadata y continúa con los que sí producen resultado.
def test_main_collects_failed_models_and_continues(tmp_path, expanded_module, monkeypatch):
    """main debe continuar si falla un modelo y registrar ese fallo en metadata."""

    captured = {}

    monkeypatch.setattr(
        expanded_module,
        "parse_args",
        lambda: types.SimpleNamespace(
            models=["ok.onnx", "bad.xml"],
            project_dir=tmp_path,
            data=None,
            subset_size=10,
            imgsz=640,
            batch=1,
            warmup=2,
            save_predictions=False,
            prediction_save_every=1000,
            device="cpu",
            run_name="test_run",
            jetson_mode="MAXN",
            jetson_clocks="si",
            export_output_dir=None,
            export_precision="fp16",
            download_coco=False,
            copy_images=False,
            overwrite_subset=False,
        ),
    )
    monkeypatch.setattr(expanded_module, "print_runtime_diagnostics", lambda device: None)
    monkeypatch.setattr(expanded_module, "prepare_coco_subset", lambda **kwargs: tmp_path / "dataset.yaml")
    images_dir = tmp_path / "data" / "coco_subset_10" / "images" / "val2017"
    images_dir.mkdir(parents=True, exist_ok=True)
    (images_dir / "img1.jpg").write_text("fake", encoding="utf-8")
    monkeypatch.setattr(
        expanded_module,
        "resolve_requested_model_paths",
        lambda **kwargs: ["ok.onnx", "bad.xml"],
    )

    # Se simula benchmark_model para que el modelo "ok.onnx" funcione y el "bad.xml" falle, permitiendo verificar que main maneja ambos casos correctamente.
    def fake_benchmark_model(**kwargs):
        if kwargs["weights"] == "bad.xml":
            raise RuntimeError("openvino no compatible")
        return expanded_module.BenchmarkResult(model="ok.onnx", map50=0.5, fps=20.0, latency_ms=50.0)

    monkeypatch.setattr(expanded_module, "benchmark_model", fake_benchmark_model)

    # Se simula save_results para capturar los resultados y metadata con los que se llama, permitiendo verificar que main pasa la información correcta incluso cuando hay modelos fallidos.
    def fake_save_results(results, output_dir, metadata):
        captured["results"] = results
        captured["output_dir"] = output_dir
        captured["metadata"] = metadata

    monkeypatch.setattr(expanded_module, "save_results", fake_save_results)

    expanded_module.main()

    assert len(captured["results"]) == 1
    assert captured["results"][0].model == "ok.onnx"
    assert captured["metadata"]["failed_models"] == [
        {"model": "bad.xml", "error": "openvino no compatible"}
    ]
