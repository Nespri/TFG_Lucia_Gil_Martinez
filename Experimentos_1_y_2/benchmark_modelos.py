#!/usr/bin/env python3
"""
Experimento 1 - Benchmark de modelos YOLO en Jetson.

Este script compara varios modelos en un subset de COCO usando PyTorch:
calcula mAP@0.5 con Ultralytics y mide latencia/FPS con inferencia batch=1
por defecto. No realiza optimizaciones como TensorRT, ONNX o cuantizacion.
"""

# Para que no se evalúen los tipos al inicio, es una buena práctica
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import time
import urllib.request
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import yaml
from tqdm import tqdm
from ultralytics import YOLO


# Nombres oficiales de las 80 clases COCO en el orden usado por YOLO.
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]

# URLs oficiales de COCO para descargar el conjunto de validacion y las anotaciones.
VAL_ZIP_URL = "http://images.cocodataset.org/zips/val2017.zip"
ANN_ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

# Extensiones habituales de imagen para recoger las muestras de validación.
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class BenchmarkResult:
    """Resultado resumido para un unico modelo."""

    model: str
    map50: float
    fps: float
    latency_ms: float


def slugify(value: str) -> str:
    """Convierte un texto en un nombre sencillo de carpeta."""

    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_") or "ejecucion"


def resolve_models_arg(models_arg: list[str]) -> list[str]:
    """Acepta una lista de modelos o un fichero .txt con un modelo por linea."""

    # Caso 1: si se pasa un unico argumento y termina en .txt, se interpreta
    # como un fichero de texto con la lista de modelos.
    if len(models_arg) == 1 and models_arg[0].lower().endswith(".txt"):
        models_file = Path(models_arg[0]).expanduser().resolve()
        if not models_file.exists():
            raise FileNotFoundError(f"No existe el fichero de modelos: {models_file}")

        models = [
            line.strip()
            for line in models_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        if not models:
            raise ValueError(f"El fichero de modelos esta vacio: {models_file}")
        return models

    # Caso 2: se han pasado los modelos directamente por CLI.
    return models_arg

# Función para parsear argumentos de linea de comandos.
def parse_args() -> argparse.Namespace:

    # Descripcion general del script.
    parser = argparse.ArgumentParser(
        description="Benchmark PyTorch de YOLOv5/YOLOv8 en un subset de COCO."
    )

    # El argumento --models acepta una lista de modelos a comparar.
    parser.add_argument(
        "--models",
        nargs="+",
        # Por defecto se comparan los modelos pequeños y nano de YOLOv5 y YOLOv8.
        default=["yolov5s.pt", "yolov8n.pt", "yolov8s.pt"],
        help="Modelos a comparar o un .txt con un modelo por linea.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Ruta a un dataset.yaml en formato Ultralytics/YOLO para usar un dataset propio en vez de COCO.",
    )

    # El argumento --project-dir define la carpeta base del experimento.
    parser.add_argument(
        "--project-dir",
        # Por defecto se usa la carpeta del script, pero se puede cambiar para organizar mejor los datos y resultados.
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Carpeta del experimento donde se guardan datos y resultados.",
    )
    # El argumento --subset-size define cuantas imágenes de COCO usar para el benchmark.
    parser.add_argument(
        "--subset-size",
        type=int,
        # Por defecto se usan 500 imágenes.
        default=500,
        help="Numero de imagenes COCO val2017 para el subset. Recomendado: 500-1000.",
    )
    # El argumento --imgsz define la resolución de entrada para la validación e inferencia.
    parser.add_argument("--imgsz", type=int, default=640, help="Resolucion fija.")
    # El argumento --batch define el tamaño de batch para la validación e inferencia.
    parser.add_argument("--batch", type=int, default=1, help="Batch para validacion/inferencia.")
    # El argumento --warmup define cuantas inferencias de calentamiento hacer antes de medir.
    parser.add_argument("--warmup", type=int, default=20, help="Inferencias de calentamiento.")
    # El argumento --device define el dispositivo PyTorch a usar.
    parser.add_argument(
        "--device",
        # Por defecto se usa "0" (GPU) si CUDA esta disponible, o "cpu" si no.
        default="0" if torch.cuda.is_available() else "cpu",
        help="Dispositivo Ultralytics/PyTorch. Ej: 0, cuda:0 o cpu.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Nombre de la ejecucion para separar resultados por condicion.",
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
    # El argumento --download-coco es un flag que indica si se deben descargar los datos de COCO si no existen.
    parser.add_argument(
        "--download-coco",
        action="store_true",
        help="Descarga COCO val2017 y annotations si no existen.",
    )

    # El argumento --copy-images indica si se copian las imagenes al subset
    # en lugar de crear enlaces simbolicos.
    parser.add_argument(
        "--copy-images",
        action="store_true",
        help="Copia imagenes al subset en vez de crear enlaces simbolicos.",
    )

    # El argumento --overwrite-subset es un flag que indica si se debe recrear el subset aunque ya exista.
    # Con esto me refiero a eliminar la carpeta del subset y volver a crearla desde cero, util si se quiere asegurar que se está usando un subset limpio o diferente.
    parser.add_argument(
        "--overwrite-subset",
        action="store_true",
        help="Recrea el subset aunque ya exista.",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Guarda una imagen anotada de validacion cada N imagenes para inspeccion visual.",
    )
    parser.add_argument(
        "--prediction-save-every",
        type=int,
        default=1000,
        help="Guarda una de cada N imagenes de validacion cuando se activa --save-predictions.",
    )

    # Se devuelven los argumentos.
    args = parser.parse_args()
    if args.prediction_save_every < 1:
        parser.error("--prediction-save-every debe ser un entero mayor o igual que 1.")
    args.models = resolve_models_arg(args.models)
    return args



# Función para descargar un fichero desde una URL con progreso.
def download_file(url: str, destination: Path) -> None:
    """Descarga un fichero mostrando progreso %."""

    # Asegura que la carpeta destino existe.
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Si el fichero ya existe, no se descarga de nuevo.
    if destination.exists():
        print(f"[OK] Ya existe: {destination}")
        return

    # Descarga el fichero con una barra de progreso.
    print(f"[DESCARGA] {url}")

    # Se hace una petición a la URL y se abre el fichero destino para escribir.
    with urllib.request.urlopen(url) as response, destination.open("wb") as out_file:
        # El total a descargar se obtiene de la cabecera Content-Length, si no existe se asume 0.
        total = int(response.headers.get("Content-Length", 0))
        # Línea para ir actualizando la barra de progreso.
        with tqdm(total=total, unit="B", unit_scale=True) as progress:
            # Mientras haya contenido para leer, se sigue leyendo y escribiendo.
            while True:
                # Trozos de un MB
                chunk = response.read(1024 * 1024)
                # Si no hay mas contenido, se rompe el bucle.
                if not chunk:
                    break
                # Se escribe el trozo en el fichero destino.
                out_file.write(chunk)
                # Se actualiza la barra de progreso con el tamaño adecuado.
                progress.update(len(chunk))


def ensure_valid_zip(url: str, zip_path: Path) -> None:
    """Comprueba que el ZIP exista y sea valido; si no, lo redescarga."""

    if zip_path.exists() and not zipfile.is_zipfile(zip_path):
        print(f"[AVISO] ZIP invalido detectado, se elimina y se vuelve a descargar: {zip_path}")
        zip_path.unlink()

    download_file(url, zip_path)

    if not zipfile.is_zipfile(zip_path):
        raise zipfile.BadZipFile(
            f"El fichero descargado no es un ZIP valido: {zip_path}"
        )



def print_runtime_diagnostics(device: str) -> None:
    """Muestra un resumen del entorno antes de medir."""

    cuda_available = torch.cuda.is_available()
    print("\n[ENTORNO]")
    print(f"- torch.cuda.is_available(): {cuda_available}")
    print(f"- device solicitado: {device}")

    if cuda_available:
        print(f"- GPU detectada: {torch.cuda.get_device_name(0)}")
    else:
        print("- GPU detectada: ninguna por PyTorch")

    if device == "cpu":
        print("[AVISO] Esta ejecucion se hara en CPU.")
    elif not cuda_available:
        print("[AVISO] Se ha pedido GPU, pero PyTorch no detecta CUDA.")
    else:
        print("[OK] Esta ejecucion intentara usar la GPU.")


def build_run_name(args: argparse.Namespace) -> str:
    """Construye un nombre de ejecucion util para comparar condiciones."""

    if args.run_name:
        return slugify(args.run_name)

    device_label = "cpu" if args.device == "cpu" else "gpu"
    if args.data is not None:
        dataset_label = Path(args.data).expanduser().stem
        return slugify(
            f"{device_label}_modo_{args.jetson_mode}_clocks_{args.jetson_clocks}_dataset_{dataset_label}"
        )
    return slugify(
        f"{device_label}_modo_{args.jetson_mode}_clocks_{args.jetson_clocks}_subset_{args.subset_size}"
    )


def build_metadata(args: argparse.Namespace) -> dict[str, object]:
    """Genera metadatos de la ejecucion."""

    return {
        "models": args.models,
        "data": str(args.data.resolve()) if args.data is not None else None,
        "dataset_mode": "custom" if args.data is not None else "coco",
        "subset_size": args.subset_size,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "warmup": args.warmup,
        "save_predictions": args.save_predictions,
        "prediction_save_every": args.prediction_save_every,
        "device_requested": args.device,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "jetson_mode": args.jetson_mode,
        "jetson_clocks": args.jetson_clocks,
    }


def log_execution_event(
    log_events: list[dict[str, object]],
    level: str,
    event: str,
    message: str,
    **extra: object,
) -> None:
    """Añade un evento legible al resumen de ejecución."""

    entry: dict[str, object] = {
        "level": level,
        "event": event,
        "message": message,
    }
    entry.update(extra)
    log_events.append(entry)


def write_execution_log(output_dir: Path, log_events: list[dict[str, object]]) -> None:
    """Escribe en disco el resumen cronológico de la ejecución."""

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "resumen_ejecucion.json").write_text(
        json.dumps(log_events, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# AUXILIAR: Función para extraer un ZIP.
def extract_zip(zip_path: Path, target_dir: Path, expected_path: Path) -> None:
    """Extrae un ZIP solo si la ruta esperada no existe."""

    # Si la ruta esperada ya existe, se asume que ya se ha extraído y no se hace nada.
    if expected_path.exists():
        print(f"[OK] Ya extraido: {expected_path}")
        return

    # Si no existe, se extrae el ZIP.
    print(f"[EXTRAE] {zip_path}")
    try:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(target_dir)
    except zipfile.BadZipFile as exc:
        raise zipfile.BadZipFile(
            f"No se pudo extraer {zip_path}. El archivo parece corrupto o incompleto."
        ) from exc


# Función ver que los datos originales de COCO están disponibles, descargándolos si es necesario.
def ensure_coco_raw(raw_dir: Path, download: bool) -> tuple[Path, Path]:
    """Comprueba o descarga los ficheros originales necesarios de COCO."""

    # Se definen las rutas esperadas para las imágenes de validación y las anotaciones.
    val_dir = raw_dir / "val2017"
    ann_path = raw_dir / "annotations" / "instances_val2017.json"

    # Si ambos ya existen, se devuelven las rutas.
    if val_dir.exists() and ann_path.exists():
        return val_dir, ann_path

    # Si no existen y no se permite descargar, se lanza un error.
    if not download:
        raise FileNotFoundError(
            "No se encontro COCO val2017. Ejecuta con --download-coco o coloca "
            f"val2017/ y annotations/instances_val2017.json dentro de {raw_dir}"
        )

    # Si se permite descargar, se descargan los ZIPs y se extraen.
    # Los datos de 2017 son un ejemplo bastante usado, pero podrían descargarse otros.
    val_zip = raw_dir / "val2017.zip"
    ann_zip = raw_dir / "annotations_trainval2017.zip"
    ensure_valid_zip(VAL_ZIP_URL, val_zip)
    ensure_valid_zip(ANN_ZIP_URL, ann_zip)
    extract_zip(val_zip, raw_dir, val_dir)
    extract_zip(ann_zip, raw_dir, ann_path)
    return val_dir, ann_path


# Función para crear el fichero YAML que Ultralytics necesita para validar el subset.
def write_dataset_yaml(dataset_dir: Path) -> Path:
    """Crea el fichero YAML que Ultralytics necesita para validar."""

    # El path del YAML
    yaml_path = dataset_dir / "coco_subset.yaml"
    # Los nombres de las clases se escriben con su indice y nombre.
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(COCO_NAMES))
    # Se escribe el YAML con las rutas relativas a dataset_dir y los nombres de las clases.
    yaml_path.write_text(
        f"path: {dataset_dir}\n"
        "train: images/val2017\n"
        "val: images/val2017\n"
        "test: images/val2017\n"
        "names:\n"
        f"{names}\n",
        encoding="utf-8",
    )
    # Se devuelve la ruta del YAML.
    return yaml_path


# Función para convertir las coordenadas de bbox de COCO a YOLO normalizado.
def coco_bbox_to_yolo(bbox: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    """Convierte bbox COCO [x, y, w, h] a YOLO [xc, yc, w, h] normalizado."""

    # COCO usa [x_min, y_min, width, height] con coordenadas absolutas.
    x, y, w, h = bbox
    # YOLO usa [x_center, y_center, width, height] con coordenadas normalizadas (0-1).
    x_center = (x + w / 2) / width
    # El centro en y se calcula sumando la mitad de la altura a y, y luego normalizando por la altura total.
    y_center = (y + h / 2) / height
    # El ancho y alto se normalizan dividiendo por el ancho y alto de la imagen respectivamente.
    return x_center, y_center, w / width, h / height


# Función para preparar un subset de COCO en formato YOLO, copiando o enlazando las imágenes y creando las etiquetas.
def prepare_coco_subset(
    raw_dir: Path,
    dataset_dir: Path,
    subset_size: int,
    download: bool,
    copy_images: bool,
    overwrite: bool,
) -> Path:
    """Genera un subset COCO en formato YOLO para validacion."""

    # Las rutas de salida para las imágenes, etiquetas y el YAML.
    images_out = dataset_dir / "images" / "val2017"
    labels_out = dataset_dir / "labels" / "val2017"
    yaml_path = dataset_dir / "coco_subset.yaml"

    # Si se indica overwrite y el dataset ya existe, se borra para crear uno nuevo.
    if overwrite and dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    # Si el YAML ya existe y hay suficientes imágenes, se asume que el subset ya está preparado.
    existing_images = list(images_out.glob("*.jpg")) if images_out.exists() else []
    # Si el YAML ya existe y hay suficientes imágenes, se asume que el subset ya está preparado.
    if yaml_path.exists() and len(existing_images) >= subset_size:
        print(f"[OK] Subset existente: {dataset_dir}")
        return yaml_path

    # Si no, se asegura que los datos originales de COCO están disponibles, descargándolos si es necesario.
    val_dir, ann_path = ensure_coco_raw(raw_dir, download)
    # Se crean las carpetas de salida para el subset.
    dataset_dir.mkdir(parents=True, exist_ok=True)
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    # Se carga el JSON de anotaciones de COCO.
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    # Se asigna un índice YOLO a cada categoría de COCO basado en su ID, asegurando que el orden de las clases en YOLO coincida con el orden original de COCO.
    category_ids = sorted(category["id"] for category in data["categories"])
    category_to_yolo = {category_id: idx for idx, category_id in enumerate(category_ids)}

    # Se agrupan las anotaciones por imagen para facilitar la creación de las etiquetas.
    annotations_by_image: dict[int, list[dict]] = defaultdict(list)
    # Solo se incluyen las anotaciones que no son "iscrowd", ya que estas no se suelen usar para entrenamiento/validación porque representan grupos de objetos difíciles de etiquetar individualmente.
    for ann in data["annotations"]:
        if ann.get("iscrowd", 0) == 0:
            annotations_by_image[ann["image_id"]].append(ann)

    # Se selecciona un subset aleatorio de imágenes, usando una semilla fija para reproducibilidad.
    rng = random.Random(42)
    images = list(data["images"])
    rng.shuffle(images)
    selected_images = images[:subset_size]

    # Se copian o enlazan las imágenes seleccionadas y se crean las etiquetas en formato YOLO.
    print(f"[SUBSET] Creando subset con {len(selected_images)} imagenes")
    for image in tqdm(selected_images):
        # src es la ruta original de la imagen en el dataset COCO, y dst es la ruta de salida en el subset.
        src = val_dir / image["file_name"]
        # dst es la ruta de salida para la imagen en el subset, que se encuentra dentro de images_out con el mismo nombre de archivo.
        dst = images_out / image["file_name"]

        # Si la imagen de destino no existe, se copia o enlaza dependiendo de la opción copy_images.
        if not dst.exists():
            # Si copy_images es True, se copia la imagen.
            if copy_images:
                shutil.copy2(src, dst)
            # Si copy_images es False, se crea un enlace simbólico a la imagen original.
            else:
                dst.symlink_to(src.resolve())


        label_lines: list[str] = []
        # Se recorren las anotaciones de la imagen actual:
        for ann in annotations_by_image.get(image["id"], []):
            # Solo se incluyen las anotaciones cuya categoría está en category_to_yolo, así solo se procesan las categorías que se han mapeado a índices YOLO.
            if ann["category_id"] not in category_to_yolo:
                continue
            # Se convierten las coordenadas de la bbox de COCO a YOLO normalizado (aux).
            x_center, y_center, width, height = coco_bbox_to_yolo(
                ann["bbox"], image["width"], image["height"]
            )
            # Si el ancho o alto es menor o igual a 0, se ignora la anotación.
            if width <= 0 or height <= 0:
                continue
            # Se obtiene el índice de clase YOLO para la categoría de la anotación.
            cls = category_to_yolo[ann["category_id"]]
            # Se crea la línea de etiqueta en formato YOLO: "cls x_center y_center width height".
            label_lines.append(
                f"{cls} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
            )

        # Se escribe el fichero de etiquetas para la imagen actual con extensión .txt dentro de labels_out.
        (labels_out / image["file_name"].replace(".jpg", ".txt")).write_text(
            "\n".join(label_lines) + ("\n" if label_lines else ""),
            encoding="utf-8",
        ) # Si no hay anotaciones, se crea un fichero vacío.

    # Finalmente, se crea el fichero YAML para el dataset y se devuelve su ruta.
    return write_dataset_yaml(dataset_dir)


def warn_if_using_custom_dataset(
    data_yaml: Path,
    subset_size: int,
    download: bool,
    copy_images: bool,
    overwrite: bool,
) -> None:
    """Avisa cuando se pasa un dataset propio y hay argumentos específicos de COCO."""

    print(f"[DATASET] Usando dataset personalizado: {data_yaml}")
    if subset_size != 500:
        print("[AVISO] --subset-size se ignora cuando se usa --data.")
    if download:
        print("[AVISO] --download-coco se ignora cuando se usa --data.")
    if copy_images:
        print("[AVISO] --copy-images se ignora cuando se usa --data.")
    if overwrite:
        print("[AVISO] --overwrite-subset se ignora cuando se usa --data.")


def load_dataset_yaml(data_yaml: Path) -> tuple[dict[str, object], Path]:
    """Carga y valida un dataset.yaml en formato Ultralytics/YOLO."""

    data_yaml = data_yaml.expanduser().resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"No existe el dataset.yaml indicado en --data: {data_yaml}")

    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"El dataset.yaml no tiene un formato valido: {data_yaml}")
    if "val" not in config:
        raise ValueError(f"El dataset.yaml debe incluir la clave 'val': {data_yaml}")
    if "names" not in config:
        raise ValueError(f"El dataset.yaml debe incluir la clave 'names': {data_yaml}")

    dataset_root = data_yaml.parent
    if "path" in config and config["path"]:
        candidate_root = Path(str(config["path"])).expanduser()
        dataset_root = candidate_root if candidate_root.is_absolute() else (data_yaml.parent / candidate_root)
        dataset_root = dataset_root.resolve()

    return config, dataset_root


def resolve_dataset_entry_paths(entry: str | list[str], dataset_root: Path, yaml_dir: Path) -> list[Path]:
    """Resuelve la entrada val/train/test del YAML a rutas reales."""

    values = entry if isinstance(entry, list) else [entry]
    resolved_paths: list[Path] = []

    for value in values:
        candidate = Path(str(value)).expanduser()
        if not candidate.is_absolute():
            candidate = (dataset_root / candidate).resolve()
            if not candidate.exists():
                alternate = (yaml_dir / Path(str(value))).resolve()
                if alternate.exists():
                    candidate = alternate
        else:
            candidate = candidate.resolve()

        if not candidate.exists():
            raise FileNotFoundError(
                f"No existe la ruta de validacion definida en dataset.yaml: {candidate}"
            )
        resolved_paths.append(candidate)

    return resolved_paths


def collect_validation_image_paths(data_yaml: Path) -> list[Path]:
    """Obtiene las imágenes de validación de un dataset personalizado."""

    config, dataset_root = load_dataset_yaml(data_yaml)
    yaml_dir = data_yaml.expanduser().resolve().parent
    image_roots = resolve_dataset_entry_paths(config["val"], dataset_root, yaml_dir)

    image_paths: list[Path] = []
    for image_root in image_roots:
        if image_root.is_dir():
            image_paths.extend(
                sorted(
                    path.resolve()
                    for path in image_root.rglob("*")
                    if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
                )
            )
        elif image_root.is_file() and image_root.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
            image_paths.append(image_root.resolve())
        else:
            raise ValueError(
                f"La entrada de validacion debe apuntar a una carpeta o imagen soportada: {image_root}"
            )

    if not image_paths:
        raise FileNotFoundError(
            f"No se encontraron imagenes de validacion en el dataset indicado: {data_yaml}"
        )
    return image_paths


def prepare_evaluation_dataset(
    raw_dir: Path,
    dataset_dir: Path,
    subset_size: int,
    download: bool,
    copy_images: bool,
    overwrite: bool,
    data_yaml_arg: Path | None,
) -> tuple[Path, list[Path], str]:
    """Resuelve el dataset a usar: COCO por defecto o un dataset personalizado."""

    if data_yaml_arg is not None:
        data_yaml = data_yaml_arg.expanduser().resolve()
        warn_if_using_custom_dataset(data_yaml, subset_size, download, copy_images, overwrite)
        image_paths = collect_validation_image_paths(data_yaml)
        return data_yaml, image_paths, "custom"

    data_yaml = prepare_coco_subset(
        raw_dir=raw_dir,
        dataset_dir=dataset_dir,
        subset_size=subset_size,
        download=download,
        copy_images=copy_images,
        overwrite=overwrite,
    )
    image_paths = sorted((dataset_dir / "images" / "val2017").glob("*.jpg"))
    return data_yaml, image_paths, "coco"


# Función para sincronizar CUDA antes de medir tiempo.
# Esto asegurar que las mediciones sean realistas y no se vean afectadas por operaciones asíncronas.
def sync_if_cuda(device: str) -> None:
    """Sincroniza CUDA para que la medicion de tiempo sea realista."""

    # Si cuda está disponible y el dispositivo no es "cpu", se sincroniza CUDA para asegurar que todas las operaciones pendientes se completen antes de medir el tiempo.
    if torch.cuda.is_available() and device != "cpu":
        torch.cuda.synchronize()


# Función para medir la latencia media e imágenes por segundo (FPS) de un modelo usando model.predict.
def measure_latency_fps(
    model: YOLO,
    image_paths: list[Path],
    imgsz: int,
    batch: int,
    device: str,
    warmup: int,
) -> tuple[float, float]:
    """Mide latencia media e imagenes por segundo usando model.predict."""

    # Se convierten las rutas de las imágenes a strings, ya que model.predict espera rutas como strings.
    sample_paths = [str(path) for path in image_paths]
    # Se seleccionan las rutas para el calentamiento, limitando a un máximo de "warmup" o al número total de imágenes si es menor.
    warmup_paths = sample_paths[: max(1, min(warmup, len(sample_paths)))]

    # Calentamiento: estabiliza CUDA, caches y kernels antes de medir.
    for path in warmup_paths:
        model.predict(path, imgsz=imgsz, device=device, batch=1, verbose=False)
    # Se sincroniza CUDA después del calentamiento para asegurar que todas las operaciones de calentamiento se completen antes de medir el tiempo.
    sync_if_cuda(device)

    # Empezamos a medir el tiempo de inferencia para el conjunto de imágenes, procesándolas en batches según el tamaño especificado.
    start = time.perf_counter()
    # Se procesan las imágenes en batches, iterando sobre las rutas de las imágenes en pasos del tamaño del batch.
    for i in range(0, len(sample_paths), batch):
        # Se selecciona el batch actual de rutas de imágenes, tomando un trozo de sample_paths desde i hasta i + batch.
        batch_paths = sample_paths[i : i + batch]
        # Se llama a model.predict con el batch actual.
        model.predict(batch_paths, imgsz=imgsz, device=device, batch=batch, verbose=False)
    # Se sincroniza CUDA después de procesar todas las imágenes.
    sync_if_cuda(device)
    # Se calcula el tiempo transcurrido desde el inicio de la medición hasta que se completó el procesamiento de todas las imágenes.
    elapsed = time.perf_counter() - start

    # Se calcula la latencia media por imagen.
    latency_ms = (elapsed / len(sample_paths)) * 1000
    # Se calcula el número de imágenes procesadas por segundo (FPS) dividiendo el número total de imágenes por el tiempo total transcurrido.
    fps = len(sample_paths) / elapsed
    # Se devuelven los valores de latencia media en milisegundos y FPS.
    return latency_ms, fps


def build_prediction_sample_dir(output_dir: Path, weights: str) -> Path:
    """Construye la carpeta donde se guardan las muestras anotadas de un modelo."""

    model_path = Path(weights)
    model_label = model_path.name if model_path.suffix else (model_path.stem or weights)
    return output_dir / "predicciones" / slugify(model_label)


def save_prediction_samples(
    weights: str,
    image_paths: list[Path],
    imgsz: int,
    device: str,
    sample_every: int,
    output_dir: Path,
) -> int:
    """Guarda una de cada N imagenes de validacion con las predicciones anotadas."""

    if sample_every < 1:
        raise ValueError("sample_every debe ser mayor o igual que 1.")

    selected_paths = image_paths[::sample_every]
    if not selected_paths:
        return 0

    prediction_dir = build_prediction_sample_dir(output_dir, weights)
    prediction_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(weights)
    saved_count = 0

    for image_path in selected_paths:
        results = model.predict(
            str(image_path),
            imgsz=imgsz,
            device=device,
            batch=1,
            conf=0.001, # AÑADIDO DESPUÉS DE LOS CONFLICTOS VAL-PRED
            verbose=False,
        )
        if not results:
            continue

        result = results[0]
        annotated = result.plot()
        output_path = prediction_dir / f"{saved_count + 1:04d}_{image_path.stem}.jpg"
        txt_output_path = prediction_dir / f"{saved_count + 1:04d}_{image_path.stem}.txt"
        plt.imsave(output_path, annotated)

        boxes = getattr(result, "boxes", None)
        label_lines: list[str] = []
        if boxes is not None and len(boxes) > 0:
            xywhn = boxes.xywhn.cpu().tolist()
            classes = boxes.cls.cpu().tolist()
            confidences = boxes.conf.cpu().tolist()
            for cls, (x_center, y_center, width, height), conf in zip(classes, xywhn, confidences):
                label_lines.append(
                    f"{int(cls)} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f} {conf:.6f}"
                )
        txt_output_path.write_text(
            "\n".join(label_lines) + ("\n" if label_lines else ""),
            encoding="utf-8",
        )
        saved_count += 1

    return saved_count


# Función para ejecutar el benchmark de un modelo: calcula mAP@0.5 y mide latencia/FPS.
def benchmark_model(
    weights: str,
    data_yaml: Path,
    image_paths: list[Path],
    imgsz: int,
    batch: int,
    device: str,
    warmup: int,
) -> BenchmarkResult:
    """Ejecuta validacion mAP@0.5 y benchmark temporal de un modelo."""

    print(f"\n[MODELO] {weights}")
    model = YOLO(weights) # Se carga el modelo con los pesos especificados.

    # Val devuelve métricas COCO calculadas sobre las etiquetas YOLO del subset.
    val_results = model.val(
        data=str(data_yaml),
        imgsz=imgsz,
        batch=batch,
        device=device,
        plots=False,
        save_json=False,
        save_txt=True,
        save_conf=True,
        verbose=False,
    )
    # Se extrae el valor de mAP@0.5 y el de latency de los resultados de validación.
    map50 = float(val_results.box.map50)
    latency_ms, fps = measure_latency_fps(model, image_paths, imgsz, batch, device, warmup)

    # Se devuelven el nombre del modelo, el mAP@0.5, los FPS y la latencia media.
    return BenchmarkResult(
        model=Path(weights).stem,
        map50=map50,
        fps=fps,
        latency_ms=latency_ms,
    )


# Función para guardar los resultados en CSV, TXT y una gráfica de FPS vs mAP@0.5.
def save_results(
    results: list[BenchmarkResult],
    output_dir: Path,
    metadata: dict[str, object],
) -> None:
    """Guarda CSV, TXT y grafica FPS vs mAP@0.5."""

    # Se asegura que la carpeta de salida existe.
    output_dir.mkdir(parents=True, exist_ok=True)
    # Se convierte la lista de resultados a un DataFrame de pandas para facilitar su manipulación y guardado.
    df = pd.DataFrame([result.__dict__ for result in results])
    # Se ordena el DataFrame por FPS descendente.
    df = df.sort_values("fps", ascending=False)
    # Se guarda el DataFrame en un fichero CSV sin el índice.
    df.to_csv(output_dir / "resultados_benchmark.csv", index=False)

    # Se guarda un resumen legible en un fichero TXT, con una tabla de los resultados.
    with (output_dir / "resultados_benchmark.txt").open("w", encoding="utf-8") as f:
        f.write("Experimento 1 - Benchmark de modelos\n")
        f.write(f"Metadatos: {json.dumps(metadata, ensure_ascii=False)}\n")
        f.write("Modelo\tmAP@0.5\tFPS\tLatencia media (ms)\n")
        for row in df.itertuples(index=False):
            f.write(f"{row.model}\t{row.map50:.4f}\t{row.fps:.2f}\t{row.latency_ms:.2f}\n")

    # Se guardan los metadatos por separado para poder comparar ejecuciones.
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Se crea una gráfica de dispersión con FPS en el eje x y mAP@0.5 en el eje y.
    plt.figure(figsize=(8, 5))
    plt.scatter(df["fps"], df["map50"], s=90)
    for _, row in df.iterrows():
        plt.annotate(row["model"], (row["fps"], row["map50"]), xytext=(6, 6), textcoords="offset points")
    plt.xlabel("FPS")
    plt.ylabel("mAP@0.5")
    plt.title("Precision vs velocidad en Jetson - PyTorch baseline")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    # Se guarda la gráfica en un fichero PNG con una resolución de 180 DPI.
    plt.savefig(output_dir / "grafica_fps_vs_map50.png", dpi=180)


# Función principal.
def main() -> None:
    output_dir: Path | None = None
    execution_log: list[dict[str, object]] = []

    # Se parsean los argumentos de línea de comandos.
    try:
        args = parse_args()
        # Se muestran diagnósticos antes de ejecutar para que el usuario pueda verificar que se está usando el dispositivo correcto y que CUDA está disponible si se ha solicitado GPU.
        print_runtime_diagnostics(args.device)
        # Se definen las rutas para los datos y resultados basados en el directorio del proyecto y el tamaño del subset.
        project_dir = args.project_dir.resolve()
        # La carpeta raw_dir es donde se esperan los datos originales de COCO.
        raw_dir = project_dir / "data" / "coco_raw"
        # La carpeta dataset_dir es donde se creará el subset de COCO con el tamaño especificado.
        dataset_dir = project_dir / "data" / f"coco_subset_{args.subset_size}"
        run_name = build_run_name(args)
        # Los resultados se centralizan en la carpeta padre TFG/resultados/benchmark/<run_name>
        # para que todas las ejecuciones queden agrupadas en una única ubicación común.
        output_dir = project_dir.parent / "resultados" / "benchmark" / run_name
        log_execution_event(
            execution_log,
            "info",
            "run_started",
            "Inicio de la ejecución de benchmark.",
            run_name=run_name,
            output_dir=str(output_dir),
        )

        # Se resuelve el dataset a evaluar. Si el usuario pasa --data, se usa su YAML;
        # si no, se mantiene el flujo tradicional basado en COCO.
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

        # Se ejecuta el benchmark para cada modelo especificado en los argumentos y almacenando los resultados.
        results: list[BenchmarkResult] = []
        for weights in args.models: # Se itera sobre cada modelo especificado en la lista de modelos.
            log_execution_event(
                execution_log,
                "info",
                "benchmark_started",
                "Inicio del benchmark de un modelo.",
                model=weights,
            )
            result = benchmark_model(
                weights=weights,
                data_yaml=data_yaml,
                image_paths=image_paths,
                imgsz=args.imgsz,
                batch=args.batch,
                device=args.device,
                warmup=args.warmup,
            )
            results.append(result)
            log_execution_event(
                execution_log,
                "info",
                "benchmark_success",
                "Benchmark completado correctamente para el modelo.",
                model=weights,
                map50=result.map50,
                fps=result.fps,
                latency_ms=result.latency_ms,
            )

        # Se guardan los resultados en los formatos especificados y se muestra un mensaje.
        metadata = build_metadata(args)
        metadata["dataset_mode"] = dataset_mode
        metadata["data_yaml_used"] = str(data_yaml)
        if args.save_predictions:
            prediction_samples_saved: dict[str, int] = {}
            log_execution_event(
                execution_log,
                "info",
                "prediction_samples_started",
                "Inicio del guardado de muestras anotadas.",
                sample_every=args.prediction_save_every,
            )
            for weights in args.models:
                saved_count = save_prediction_samples(
                    weights=weights,
                    image_paths=image_paths,
                    imgsz=args.imgsz,
                    device=args.device,
                    sample_every=args.prediction_save_every,
                    output_dir=output_dir,
                )
                prediction_samples_saved[weights] = saved_count
                log_execution_event(
                    execution_log,
                    "info",
                    "prediction_samples_saved",
                    "Muestras anotadas guardadas para el modelo.",
                    model=weights,
                    saved_count=saved_count,
                )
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
