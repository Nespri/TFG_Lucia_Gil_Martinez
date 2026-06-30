#!/usr/bin/env python3
"""
Experimento 3 - Benchmark de resoluciones para modelos YOLO en Jetson.

Este script compara varios modelos YOLO en formato .pt/.pth usando distintas
resoluciones de entrada (imgsz) sobre un mismo subset de COCO.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from ultralytics import YOLO


# Se reutilizan las funciones comunes del experimento 1 para no duplicar la lógica de preparación de COCO, lectura de modelos y medición de tiempos.
EXPERIMENTO1_DIR = Path(__file__).resolve().parents[1] / "Experimentos_1_y_2"
if str(EXPERIMENTO1_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTO1_DIR))

from benchmark_modelos import (  # noqa: E402
    log_execution_event,
    measure_latency_fps,
    prepare_evaluation_dataset,
    resolve_models_arg,
    save_prediction_samples,
    write_execution_log,
)


# Estructura de datos para almacenar resultados de cada modelo y resolución.
@dataclass
class ResolutionBenchmarkResult:
    """Resultado resumido para un modelo en una resolucion concreta."""

    model: str
    imgsz: int
    map50: float
    fps: float
    latency_ms: float


# Función para convertir un texto en un nombre sencillo de carpeta.
def slugify(value: str) -> str:
    """Convierte un texto en un nombre sencillo de carpeta."""

    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_") or "ejecucion"


def build_run_name(args: argparse.Namespace) -> str:
    """Construye un nombre de ejecucion util para separar resultados."""

    if getattr(args, "run_name", None):
        return slugify(args.run_name)

    device_label = "cpu" if args.device == "cpu" else "gpu"
    dataset_label = Path(args.data).expanduser().stem if args.data is not None else f"subset_{args.subset_size}"
    return slugify(
        f"{device_label}_modo_{args.jetson_mode}_clocks_{args.jetson_clocks}_{dataset_label}_resoluciones"
    )

# Función para resolver el argumento de resoluciones, permitiendo tanto una lista directa como un fichero .txt con una por línea.
def resolve_imgsz_arg(imgsz_arg: list[str]) -> list[int]:
    """Acepta una lista de resoluciones o un fichero .txt con una por línea."""

    # Si se proporciona un único argumento que termina en .txt, se interpreta como un fichero de resoluciones.
    if len(imgsz_arg) == 1 and imgsz_arg[0].lower().endswith(".txt"):
        imgsz_file = Path(imgsz_arg[0]).expanduser().resolve()
        # Si el fichero no existe, se lanza un error claro.
        if not imgsz_file.exists():
            raise FileNotFoundError(f"No existe el fichero de resoluciones: {imgsz_file}")

        # Se leen las resoluciones del fichero, ignorando líneas vacías y comentarios (líneas que empiezan con #).
        values = [
            int(line.strip())
            for line in imgsz_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    # Si se proporcionan varias resoluciones directamente en la línea de comandos, se convierten a enteros.
    else:
        values = [int(value) for value in imgsz_arg]
    # Se verifica que se haya obtenido al menos una resolución válida, de lo contrario se lanza un error.
    if not values:
        raise ValueError("Debes indicar al menos una resolucion imgsz.")
    return values


# Función para parsear los argumentos de línea de comandos.
def parse_args() -> argparse.Namespace:
    # Se define el parser con descripciones claras y se añaden los argumentos necesarios para el experimento.
    parser = argparse.ArgumentParser(
        description="Benchmark de YOLO .pt/.pth comparando varias resoluciones imgsz."
    )
    # El argumento --models acepta una lista de modelos o un fichero .txt con un modelo por línea.
    parser.add_argument(
        "--models",
        nargs="+",
        default=["yolov8n.pt"],
        help="Modelos .pt/.pth a comparar o un .txt con un modelo por linea.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Ruta a un dataset.yaml en formato Ultralytics/YOLO para usar un dataset propio en vez de COCO.",
    )
    # El argumento --imgsz acepta una lista de resoluciones o un fichero .txt con una resolución por línea.
    parser.add_argument(
        "--imgsz",
        nargs="+",
        default=["320", "480", "640"],
        help="Lista de resoluciones o un .txt con una resolucion por linea.",
    )
    # El argumento --project-dir define la carpeta base del experimento donde se guardarán los datos y resultados. Por defecto es la carpeta del script.
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Carpeta del experimento donde se guardan datos y resultados.",
    )
    # El argumento --subset-size define cuántas imágenes de COCO se usarán para el benchmark.
    parser.add_argument(
        "--subset-size",
        type=int,
        default=500,
        help="Numero de imagenes COCO val2017 para el subset. Recomendado: 500-1000.",
    )
    # El argumento --batch define el tamaño de batch para validación e inferencia. Se recomienda usar 1 para medir latencias reales en Jetson.
    parser.add_argument("--batch", type=int, default=1, help="Batch para validacion/inferencia.")
    # El argumento --warmup define cuántas inferencias de calentamiento se harán antes de medir latencias, para estabilizar el rendimiento.
    parser.add_argument("--warmup", type=int, default=10, help="Inferencias de calentamiento.")
    # El argumento --device permite especificar el dispositivo para PyTorch/Ultralytics, con un valor por defecto que usa GPU si está disponible o CPU en caso contrario.
    parser.add_argument(
        "--device",
        default="0" if torch.cuda.is_available() else "cpu",
        help="Dispositivo Ultralytics/PyTorch. Ej: 0, cuda:0 o cpu.",
    )
    parser.add_argument(
        "--jetson-mode",
        default="no_indicado",
        help="Modo de energia usado segun nvpmodel. Ej: MAXN, 15W, modo_0.",
    )
    parser.add_argument(
        "--jetson-clocks",
        choices=["si", "no", "no_indicado"],
        default="no_indicado",
        help="Indica si se activo jetson_clocks antes del benchmark.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Nombre de la ejecucion para separar resultados en carpetas distintas.",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Guarda imagenes de validacion anotadas para inspeccion visual.",
    )
    parser.add_argument(
        "--prediction-save-every",
        type=int,
        default=1000,
        help="Guarda una de cada N imagenes de validacion cuando se usa --save-predictions.",
    )
    # El argumento --download-coco permite descargar automáticamente el dataset COCO y sus anotaciones si no están presentes.
    parser.add_argument(
        "--download-coco",
        action="store_true",
        help="Descarga COCO val2017 y annotations si no existen.",
    )
    # El argumento --copy-images permite copiar las imágenes al subset en lugar de crear enlaces simbólicos.
    parser.add_argument(
        "--copy-images",
        action="store_true",
        help="Copia imagenes al subset en vez de crear enlaces simbolicos.",
    )
    # El argumento --overwrite-subset permite recrear el subset de COCO aunque ya exista, lo que es útil para asegurarse de que se está usando un conjunto limpio.
    parser.add_argument(
        "--overwrite-subset",
        action="store_true",
        help="Recrea el subset aunque ya exista.",
    )

    # Se parsean los argumentos y se resuelven las listas de modelos y resoluciones, validando que los modelos sean archivos .pt/.pth.
    args = parser.parse_args()
    args.models = resolve_models_arg(args.models)
    args.imgsz = resolve_imgsz_arg(args.imgsz)

    # Se limita este experimento a pesos PyTorch, ya que no trabaja con exportaciones.
    invalid_models = [model for model in args.models if Path(model).suffix.lower() not in {".pt", ".pth"}]
    # Si se encuentran modelos con extensiones no válidas, se lanza un error indicando cuáles son los inválidos.
    if invalid_models:
        raise ValueError(
            "Experimento 3 solo admite modelos .pt/.pth. Invalidos: "
            + ", ".join(invalid_models)
        )
    if args.prediction_save_every < 1:
        raise ValueError("--prediction-save-every debe ser mayor o igual que 1.")
    return args


# Función principal para ejecutar el benchmark de un modelo a una resolución específica, midiendo mAP@0.5, latencia y FPS.
def benchmark_model_at_resolution(
    weights: str,
    imgsz: int,
    data_yaml: Path,
    image_paths: list[Path],
    batch: int,
    device: str,
    warmup: int,
) -> ResolutionBenchmarkResult:
    """Ejecuta validacion mAP@0.5 y benchmark temporal para un modelo y una resolucion."""

    # Imprime el modelo y la resolución que se va a evaluar.
    print(f"\n[MODELO] {weights} @ imgsz={imgsz}")
    model = YOLO(weights)

    # Se ejecuta la validación para obtener mAP@0.5.
    val_results = model.val(
        data=str(data_yaml),
        imgsz=imgsz,
        batch=batch,
        device=device,
        plots=False,
        save_json=False,
        verbose=False,
    )
    # Se extrae el valor de mAP@0.5 del resultado de validación.
    map50 = float(val_results.box.map50)
    # Se mide la latencia media y los FPS utilizando la función común del experimento 1.
    latency_ms, fps = measure_latency_fps(model, image_paths, imgsz, batch, device, warmup)

    # Se devuelve un objeto ResolutionBenchmarkResult con los resultados obtenidos para este modelo y resolución.
    return ResolutionBenchmarkResult(
        model=Path(weights).name,
        imgsz=imgsz,
        map50=map50,
        fps=fps,
        latency_ms=latency_ms,
    )


# Función para guardar los resultados en CSV, TXT y una gráfica de FPS vs mAP@0.5.
def save_results(results: list[ResolutionBenchmarkResult], output_dir: Path, metadata: dict[str, object]) -> None:
    """Guarda CSV, TXT y una gráfica conjunta de FPS vs mAP@0.5."""

    # Se asegura de que el directorio de salida exista, creando las carpetas necesarias si no existen.
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([result.__dict__ for result in results])
    df = df.sort_values(["model", "imgsz"], ascending=[True, True])
    df.to_csv(output_dir / "resultados_experimento3.csv", index=False)

    # Se guarda un resumen en formato TXT con los resultados y los metadatos del experimento.
    with (output_dir / "resultados_experimento3.txt").open("w", encoding="utf-8") as f:
        f.write("Experimento 3 - Benchmark de resoluciones\n")
        f.write(f"Metadatos: {json.dumps(metadata, ensure_ascii=False)}\n")
        f.write("Modelo\timgsz\tmAP@0.5\tFPS\tLatencia media (ms)\n")
        for row in df.itertuples(index=False):
            f.write(f"{row.model}\t{row.imgsz}\t{row.map50:.4f}\t{row.fps:.2f}\t{row.latency_ms:.2f}\n")

    # Se guarda un fichero JSON con los resultados estructurados y los metadatos, para facilitar su análisis posterior.
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Se genera una gráfica de dispersión que muestra la relación entre FPS y mAP@0.5.
    plt.figure(figsize=(10, 6))
    for _, row in df.iterrows():
        plt.scatter(row["fps"], row["map50"], s=90)
        plt.annotate(
            f'{row["model"]} @ {row["imgsz"]}',
            (row["fps"], row["map50"]),
            xytext=(6, 6),
            textcoords="offset points",
        )
    plt.xlabel("FPS")
    plt.ylabel("mAP@0.5")
    plt.title("Experimento 3 - Resolucion de entrada vs precision/velocidad")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_dir / "grafica_fps_vs_map50_resoluciones.png", dpi=180)


# Función principal que orquesta la ejecución del experimento, desde la preparación de datos hasta la ejecución de benchmarks y el guardado de resultados.
def main() -> None:
    output_dir: Path | None = None
    execution_log: list[dict[str, object]] = []

    # Se parsean los argumentos de línea de comandos y se resuelven las rutas para los datos y resultados.
    try:
        args = parse_args()
        # Se resuelven las rutas para el directorio del proyecto, el directorio de datos de COCO, el directorio del subset preparado y el directorio de resultados.
        project_dir = args.project_dir.resolve()
        raw_dir = project_dir / "data" / "coco_raw"
        dataset_dir = project_dir / "data" / f"coco_subset_{args.subset_size}"
        run_name = build_run_name(args)
        # Los resultados se centralizan en la carpeta padre TFG/resultados/resoluciones/<run_name>
        # para no repartir salidas entre carpetas hijas del proyecto.
        output_dir = project_dir.parent / "resultados" / "resoluciones" / run_name
        log_execution_event(
            execution_log,
            "info",
            "run_started",
            "Inicio de la ejecución del benchmark de resoluciones.",
            run_name=run_name,
            output_dir=str(output_dir),
        )

        # Se prepara el subset de COCO, obteniendo la ruta al fichero data.yaml que describe el dataset para Ultralytics, y se obtiene la lista de rutas a las imágenes del subset.
        data_yaml, image_paths, dataset_mode = prepare_evaluation_dataset(
            raw_dir=raw_dir,
            dataset_dir=dataset_dir,
            subset_size=args.subset_size,
            download=args.download_coco,
            copy_images=args.copy_images,
            overwrite=args.overwrite_subset,
            data_yaml_arg=args.data,
        )
        log_execution_event(
            execution_log,
            "info",
            "dataset_selected",
            "Dataset preparado para la evaluación.",
            dataset_mode=dataset_mode,
            data_yaml=str(data_yaml),
            image_count=len(image_paths),
        )

        results: list[ResolutionBenchmarkResult] = []
        prediction_samples_saved: dict[str, int] = {}
        for weights in args.models:
            for imgsz in args.imgsz:
                log_execution_event(
                    execution_log,
                    "info",
                    "benchmark_started",
                    "Inicio del benchmark para una combinación modelo-resolución.",
                    model=weights,
                    imgsz=imgsz,
                )
                result = benchmark_model_at_resolution(
                    weights=weights,
                    imgsz=imgsz,
                    data_yaml=data_yaml,
                    image_paths=image_paths,
                    batch=args.batch,
                    device=args.device,
                    warmup=args.warmup,
                )
                results.append(result)
                log_execution_event(
                    execution_log,
                    "info",
                    "benchmark_success",
                    "Benchmark completado correctamente para la combinación modelo-resolución.",
                    model=weights,
                    imgsz=imgsz,
                    map50=result.map50,
                    fps=result.fps,
                    latency_ms=result.latency_ms,
                )
                if args.save_predictions:
                    sample_output_dir = output_dir / f"imgsz_{imgsz}"
                    saved_count = save_prediction_samples(
                        weights=weights,
                        image_paths=image_paths,
                        imgsz=imgsz,
                        device=args.device,
                        sample_every=args.prediction_save_every,
                        output_dir=sample_output_dir,
                    )
                    prediction_key = f"{Path(weights).name}@{imgsz}"
                    prediction_samples_saved[prediction_key] = saved_count
                    log_execution_event(
                        execution_log,
                        "info",
                        "prediction_samples_saved",
                        "Muestras de prediccion guardadas para la combinación modelo-resolución.",
                        model=weights,
                        imgsz=imgsz,
                        sample_every=args.prediction_save_every,
                        saved_count=saved_count,
                    )

        metadata = {
            "models": args.models,
            "data": str(args.data.resolve()) if args.data is not None else None,
            "dataset_mode": dataset_mode,
            "data_yaml_used": str(data_yaml),
            "run_name": run_name,
            "imgsz": args.imgsz,
            "subset_size": args.subset_size,
            "batch": args.batch,
            "warmup": args.warmup,
            "device": args.device,
            "jetson_mode": args.jetson_mode,
            "jetson_clocks": args.jetson_clocks,
            "save_predictions": args.save_predictions,
            "prediction_save_every": args.prediction_save_every,
        }
        if args.save_predictions:
            metadata["prediction_samples_saved"] = prediction_samples_saved
        save_results(results, output_dir, metadata)
        log_execution_event(
            execution_log,
            "info",
            "results_saved",
            "Resultados y metadatos guardados en disco.",
            output_dir=str(output_dir),
        )
        print(f"\n[FIN] Resultados guardados en: {output_dir}")
    except Exception as exc:
        if output_dir is not None:
            log_execution_event(
                execution_log,
                "error",
                "run_failed",
                "La ejecución terminó con un error no recuperado.",
                error=str(exc),
            )
        raise
    finally:
        if output_dir is not None:
            log_execution_event(
                execution_log,
                "info",
                "run_finished",
                "Fin de la ejecución.",
            )
            write_execution_log(output_dir, execution_log)


if __name__ == "__main__":
    main()
