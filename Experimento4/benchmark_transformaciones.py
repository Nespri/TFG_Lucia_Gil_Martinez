#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from ultralytics import YOLO

# Se obtiene la ruta del directorio Experimentos_1_y_2 y se agrega al sys.path para poder importar módulos desde allí.
EXPERIMENTOS_1_2_DIR = Path(__file__).resolve().parents[1] / "Experimentos_1_y_2"
if str(EXPERIMENTOS_1_2_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTOS_1_2_DIR))

# Se importan funciones auxiliares desde benchmark_modelos.py y benchmark_modelos_expanded.py
from benchmark_modelos import (
    collect_validation_image_paths,
    load_dataset_yaml,
    log_execution_event,
    prepare_evaluation_dataset,
    resolve_dataset_entry_paths,
    save_prediction_samples,
    slugify,
    sync_if_cuda,
    write_execution_log,
)
from benchmark_modelos_expanded import (
    resolve_requested_model_paths,
)

# Se importan funciones de transformación de imágenes desde transformations.py
from transformations import apply_color_transform, rotate_image, rotate_yolo_labels

# Se definen constantes para extensiones de imagen soportadas y opciones de transformación de color
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLOR_TRANSFORM_CHOICES = ["none", "grayscale", "warm", "cool", "green_tint", "red_tint", "blue_tint"]

# Clase para almacenar los resultados del benchmark de transformaciones.
@dataclass
class TransformBenchmarkResult:
    condition: str # Nombre de la condición evaluada (por ejemplo, "original" o "transformado").
    transformations: str # Descripción de las transformaciones aplicadas.
    map50: float # Valor de mAP@0.5 obtenido durante la evaluación de la condición.
    fps: float # Velocidad de procesamiento en cuadros por segundo (frames per second) durante la evaluación de la condición.
    latency_ms: float # Latencia promedio en milisegundos durante la evaluación de la condición.

# Clase para almacenar especificaciones de condiciones de evaluación, incluyendo nombre, grados de rotación y transformación de color.
@dataclass
class ConditionSpec:
    name: str # Nombre de la condición (por ejemplo, "original" o "transformado").
    rotate_degrees: float | None # Grados de rotación aplicados a la imagen (None si no se aplica rotación).
    color_transform: str # Tipo de transformación de color aplicada a la imagen (por ejemplo, "none", "grayscale", "warm", etc.).



# Función para construir un nombre de ejecución basado en los argumentos proporcionados.
def build_run_name(args: argparse.Namespace) -> str:
    # Si se proporciona un nombre de ejecución explícito, se utiliza ese nombre.
    if getattr(args, "run_name", None):
        return slugify(args.run_name)

    # Si no se proporciona un nombre de ejecución, se construye un nombre basado en el modelo, dataset y transformaciones aplicadas.
    dataset_label = Path(args.data).expanduser().stem if args.data is not None else f"subset_{args.subset_size}"
    transform_label = build_transform_descriptor(
        rotate_degrees=args.rotate_degrees if args.enable_rotate else None,
        color_transform=args.color_transform,
    )
    return slugify(f"transform_{Path(args.model).stem}_{dataset_label}_{transform_label}")



# Función para construir una descripción de las transformaciones aplicadas a la imagen.
def build_transform_descriptor(rotate_degrees: float | None, color_transform: str) -> str:
    # Se construye una lista de partes de la descripción de la transformación.
    parts: list[str] = []
    # Se agrega la rotación a la descripción si se especifica.
    if rotate_degrees is not None:
        parts.append(f"rotate_{rotate_degrees:g}")
    # Se agrega la transformación de color a la descripción si se especifica y no es "none".
    if color_transform != "none":
        parts.append(color_transform)
    # Se unen las partes de la descripción con guiones bajos y se devuelve la cadena resultante. Si no hay transformaciones, se devuelve "original".
    return "_".join(parts) if parts else "original"


# Función para analizar los argumentos de línea de comandos y devolver un objeto Namespace con los valores proporcionados.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark de robustez visual comparando un dataset original contra su versión transformada."
    )
    parser.add_argument("--model", required=True, help="Modelo único a evaluar.") # Se requiere un argumento --model que especifique el modelo a evaluar.
    parser.add_argument("--data", type=Path, default=None, help="dataset.yaml propio en formato Ultralytics/YOLO.") # Argumento opcional --data que especifica la ruta a un archivo dataset.yaml propio en formato Ultralytics/YOLO.
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent) # Argumento opcional --project-dir que especifica el directorio del proyecto.
    parser.add_argument("--export-output-dir", type=Path, default=None) # Argumento opcional --export-output-dir que especifica el directorio de salida para exportaciones.
    parser.add_argument("--subset-size", type=int, default=500) # Argumento opcional --subset-size que especifica el tamaño del subconjunto de datos a utilizar para la evaluación.
    parser.add_argument("--imgsz", type=int, default=640) # Argumento opcional --imgsz que especifica el tamaño de la imagen a utilizar durante la evaluación.
    parser.add_argument("--batch", type=int, default=1) # Argumento opcional --batch que especifica el tamaño del lote a utilizar durante la evaluación.
    parser.add_argument("--warmup", type=int, default=10) # Argumento opcional --warmup que especifica el número de iteraciones de calentamiento antes de medir el rendimiento.
    parser.add_argument(
        "--device",
        default="0" if torch.cuda.is_available() else "cpu",
        help="Dispositivo Ultralytics/PyTorch. Ej: 0, cuda:0 o cpu.", # Argumento opcional --device que especifica el dispositivo a utilizar para la evaluación (por defecto, se utiliza la GPU si está disponible, de lo contrario, se utiliza la CPU).
    )
    parser.add_argument("--run-name", default=None) # Argumento opcional --run-name que permite especificar un nombre de ejecución personalizado para los resultados del benchmark.
    parser.add_argument("--jetson-mode", default="no_indicado") # Argumento opcional --jetson-mode que permite indicar si se está ejecutando en un dispositivo Jetson (si/no/no_indicado).
    parser.add_argument("--jetson-clocks", choices=["si", "no", "no_indicado"], default="no_indicado") # Argumento opcional --jetson-clocks que permite indicar si se han activado los relojes de rendimiento en un dispositivo Jetson (si/no/no_indicado).
    parser.add_argument("--download-coco", action="store_true") # Argumento opcional --download-coco que indica si se debe descargar el dataset COCO si no está presente.
    parser.add_argument("--copy-images", action="store_true") # Argumento opcional --copy-images que indica si se deben copiar las imágenes del dataset a un directorio de trabajo temporal.
    parser.add_argument("--overwrite-subset", action="store_true") # Argumento opcional --overwrite-subset que indica si se debe sobrescribir un subconjunto de datos existente.
    parser.add_argument("--export-precision", choices=["fp32", "fp16", "int8"], default=None) # Argumento opcional --export-precision que permite especificar la precisión de exportación del modelo (fp32, fp16 o int8).
    parser.add_argument("--save-predictions", action="store_true") # Argumento opcional --save-predictions que indica si se deben guardar las predicciones de las imágenes evaluadas.
    parser.add_argument("--prediction-save-every", type=int, default=1000) # Argumento opcional --prediction-save-every que especifica cada cuántas imágenes se deben guardar las predicciones (por defecto, cada 1000 imágenes).
    parser.add_argument("--enable-rotate", action="store_true") # Argumento opcional --enable-rotate que indica si se debe evaluar la condición con rotación aplicada.
    parser.add_argument("--rotate-degrees", type=float, default=None) # Argumento opcional --rotate-degrees que especifica los grados de rotación a aplicar si se habilita la rotación.
    parser.add_argument("--color-transform", choices=COLOR_TRANSFORM_CHOICES, default="none") # Argumento opcional --color-transform que permite especificar la transformación de color a aplicar (por defecto, "none").

    args = parser.parse_args()
    # Si el argumento --prediction-save-every es menor que 1, se genera un error de análisis de argumentos.
    if args.prediction_save_every < 1:
        parser.error("--prediction-save-every debe ser un entero mayor o igual que 1.")
    # Si --enable-rotate está activado, se debe proporcionar un valor para --rotate-degrees.
    if args.enable_rotate and args.rotate_degrees is None:
        parser.error("Si se activa la rotación, debes indicar --rotate-degrees.")
    # Si --enable-rotate no está activado, se establece rotate_degrees en None.
    if not args.enable_rotate:
        args.rotate_degrees = None
    return args


# Función para resolver la ruta del archivo de etiquetas correspondiente a una imagen dada.
def resolve_label_path(image_path: Path) -> Path:
    # Se convierte la ruta de la imagen en una lista de partes para analizar su estructura.
    parts = list(image_path.parts)
    # Si la ruta contiene un directorio llamado "images", se reemplaza por "labels" y se cambia la extensión a ".txt" para obtener la ruta del archivo de etiquetas correspondiente.
    if "images" in parts:
        image_index = parts.index("images")
        label_parts = parts[:]
        label_parts[image_index] = "labels"
        label_path = Path(*label_parts).with_suffix(".txt")
        return label_path
    return image_path.with_suffix(".txt") # Si no se encuentra un directorio "images", se devuelve la ruta de la imagen con la extensión cambiada a ".txt" como ruta del archivo de etiquetas correspondiente.


# Función para cargar las etiquetas YOLO desde un archivo de texto dado.
def load_yolo_labels(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    # Si el archivo de etiquetas no existe, se devuelve una lista vacía.
    if not label_path.exists():
        return []

    # Se inicializa una lista para almacenar las etiquetas cargadas.
    labels: list[tuple[int, float, float, float, float]] = []
    # Se lee el contenido del archivo de etiquetas línea por línea, se eliminan los espacios en blanco y se procesan las líneas no vacías.
    for line in label_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        # Si la línea está vacía después de eliminar los espacios en blanco, se omite.
        if not stripped:
            continue
        # Se divide la línea en partes y se extraen los valores de clase, centro x, centro y, ancho y alto. Se convierten a los tipos de datos apropiados y se agregan a la lista de etiquetas.
        cls, x_center, y_center, width, height = stripped.split()[:5]
        # Se agregan las etiquetas a la lista como tuplas de (clase, centro x, centro y, ancho, alto) con los valores convertidos a los tipos de datos adecuados.
        labels.append((int(cls), float(x_center), float(y_center), float(width), float(height)))
    return labels


# Función para cargar una imagen y sus etiquetas YOLO correspondientes desde un archivo de imagen dado.
def load_image_and_labels(image_path: Path) -> tuple[Image.Image, list[tuple[int, float, float, float, float]]]:
    # Se abre la imagen utilizando PIL y se convierte a formato RGB.
    image = Image.open(image_path).convert("RGB")
    # Se cargan las etiquetas YOLO correspondientes a la imagen.
    labels = load_yolo_labels(resolve_label_path(image_path))
    # Se devuelve la imagen y las etiquetas como una tupla.
    return image, labels

# Función para aplicar una condición de transformación a una imagen y sus etiquetas YOLO correspondientes.
def apply_condition(
    # Se obtiene la imagen y las etiquetas, además de la condición de transformación a aplicar.
    image: Image.Image,
    labels: list[tuple[int, float, float, float, float]],
    condition: ConditionSpec,
) -> tuple[Image.Image, list[tuple[int, float, float, float, float]]]: # Se devuelve la imagen transformada y las etiquetas transformadas como una tupla.
    transformed_image = image
    transformed_labels = list(labels)

    # Si la condición especifica una rotación, se aplica la rotación a la imagen y se ajustan las etiquetas YOLO correspondientes.
    if condition.rotate_degrees is not None:
        # Se rota la imagen utilizando la función rotate_image y se ajustan las etiquetas YOLO utilizando la función rotate_yolo_labels.
        transformed_image = rotate_image(transformed_image, condition.rotate_degrees)
        transformed_labels = rotate_yolo_labels(transformed_labels, condition.rotate_degrees)

    # Si la condición especifica una transformación de color diferente a "none", se aplica la transformación de color a la imagen.
    if condition.color_transform != "none":
        transformed_image = apply_color_transform(transformed_image, condition.color_transform)

    return transformed_image, transformed_labels

# Función para construir una lista de condiciones basadas en los argumentos proporcionados.
def build_conditions(args: argparse.Namespace) -> list[ConditionSpec]:
    # Se crea una condición transformada basada en los argumentos proporcionados.
    transformed_condition = ConditionSpec(
        name="transformado", # Nombre de la condición transformada.
        rotate_degrees=args.rotate_degrees if args.enable_rotate else None, # Grados de rotación si se habilita la rotación, si no, None.
        color_transform=args.color_transform, # Transformación de color especificada en los argumentos.
    )
    # Se crea una lista de condiciones que incluye la condición original.
    conditions = [ConditionSpec(name="original", rotate_degrees=None, color_transform="none")]
    # Si la condición transformada tiene una rotación o una transformación de color diferente a "none":
    if transformed_condition.rotate_degrees is not None or transformed_condition.color_transform != "none":
        # Se agrega la condición transformada a la lista de condiciones.
        conditions.append(transformed_condition)
    return conditions # Se devuelvela lista de condiciones.



# Función para convertir los resultados de predicción de YOLO en una lista de tuplas que contienen la clase, la confianza y las coordenadas de la caja delimitadora.
# Es necesaria para convertir los resultados de predicción de YOLO en un formato más manejable, que se
def result_boxes_to_predictions(result) -> list[tuple[int, float, list[float]]]:
    # Se obtiene el atributo "boxes" del resultado de predicción.
    boxes = getattr(result, "boxes", None)
    # Si no hay cajas o la lista está vacía, se devuelve una lista vacía.
    if boxes is None or len(boxes) == 0:
        return []

    # Se extraen las coordenadas de las cajas delimitadoras, las clases y las confianzas de los resultados de predicción.
    xyxy = boxes.xyxy.cpu().tolist()
    # Se convierten las clases y las confianzas a listas de Python.
    classes = boxes.cls.cpu().tolist()
    # Se convierten las confianzas a listas de Python.
    confidences = boxes.conf.cpu().tolist()
    # Se convierten las predicciones en una lista de tuplas que contienen la clase, la confianza y las coordenadas de la caja delimitadora.
    predictions: list[tuple[int, float, list[float]]] = []
    # Se itera sobre las clases, umbrales de confianza y valores de coordenadas de las cajas delimitadoras para construir la lista de predicciones.
    for cls, conf, coords in zip(classes, confidences, xyxy):
        predictions.append((int(cls), float(conf), [float(value) for value in coords]))
    return predictions # Se devuelve la lista de predicciones.



# Función para convertir una etiqueta YOLO en formato (clase, x_centro, y_centro, ancho, alto) a un formato de caja delimitadora (clase, [x1, y1, x2, y2]) en coordenadas absolutas.
def yolo_label_to_xyxy(label: tuple[int, float, float, float, float], image_width: int, image_height: int) -> tuple[int, list[float]]:
    # Se extraen los valores de clase, centro x, centro y, ancho y alto de la etiqueta YOLO.
    cls, x_center, y_center, width, height = label
    # Se calcula el ancho de la caja delimitadora en coordenadas absolutas multiplicando el ancho normalizado por el ancho de la imagen.
    box_width = width * image_width
    # Se calcula el alto de la caja delimitadora en coordenadas absolutas multiplicando el alto normalizado por el alto de la imagen.
    box_height = height * image_height
    # Se calcula el centro x absoluto multiplicando el centro x normalizado por el ancho de la imagen.
    x_center_abs = x_center * image_width
    # Se calcula el centro y absoluto multiplicando el centro y normalizado por el alto de la imagen.
    y_center_abs = y_center * image_height
    # Se calculan las coordenadas de la esquina superior izquierda de la caja (x1, y1)
    x1 = x_center_abs - box_width / 2
    y1 = y_center_abs - box_height / 2
    # Se calculan las coordenadas de la esquina superior derecha de la caja (x2, y2)
    x2 = x_center_abs + box_width / 2
    y2 = y_center_abs + box_height / 2
    # Se devuelve la clase y las coordenadas de la caja delimitadora en formato [x1, y1, x2, y2].
    return cls, [x1, y1, x2, y2]


# Función para calcular el Intersection over Union (IoU) entre dos cajas delimitadoras.
# EL IoU es una métrica que mide la superposición entre dos cajas delimitadoras y se utiliza comúnmente en tareas de detección de objetos para evaluar la precisión de las predicciones.
def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    # Se calculan las coordenadas de la intersección entre las dos cajas delimitadoras.
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    # Se calcula el ancho y alto de la intersección.
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    intersection = inter_w * inter_h
    # Si la intersección es menor o igual a cero, se devuelve 0.0 como IoU.
    if intersection <= 0:
        return 0.0

    # Se calculan las áreas de las cajas A y B, siendo A la predicción y B la caja de verdad.
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    # Se calcula la unión de las dos cajas como la suma de sus áreas menos la intersección.
    union = area_a + area_b - intersection
    # Si la unión es menor o igual a cero, se devuelve 0.0 como IoU.
    if union <= 0:
        return 0.0
    return intersection / union # Se devuelve el valor de IoU como la relación entre la intersección y la unión de las dos cajas delimitadoras.


# Función para calcular el Average Precision (AP) a partir de los valores de recall y precision.
def compute_average_precision(recalls: np.ndarray, precisions: np.ndarray) -> float:
    # Se agregan valores de recall y precision al inicio y al final para asegurar que el cálculo del AP sea correcto.
    # Es para que la curva de precision-recall comience en (0,1) y termine en (1,0), lo que es necesario para calcular el área bajo la curva correctamente.
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    # Se asegura que la precision sea monótonamente no decreciente, lo que significa que la precision no puede disminuir a medida que aumenta el recall.
    for index in range(len(mpre) - 1, 0, -1):
        mpre[index - 1] = max(mpre[index - 1], mpre[index])
    # Se identifican los puntos donde cambia el valor de recall para calcular el área bajo la curva de precision-recall.
    changing_points = np.where(mrec[1:] != mrec[:-1])[0]
    # Se calcula el Average Precision (AP) como la suma de las áreas bajo la curva de precision-recall utilizando los puntos donde cambia el valor de recall.
    return float(np.sum((mrec[changing_points + 1] - mrec[changing_points]) * mpre[changing_points + 1]))


# Función para calcular el mAP@0.5 a partir de las predicciones y las cajas de verdad.
# Recibe un diccionario de predicciones por imagen y un diccionario de cajas de verdad por imagen, y devuelve el mAP@0.5.
def compute_map50(
    predictions_by_image: dict[str, list[tuple[int, float, list[float]]]],
    gt_by_image: dict[str, list[tuple[int, list[float]]]],
) -> float:
    # Obtiene qué clases hay en el ground truth (cajas de verdad) y las ordena.
    class_ids = sorted({cls for labels in gt_by_image.values() for cls, _ in labels})
    # Si no hay clases en el ground truth, se devuelve 0.0 como mAP@0.5.
    if not class_ids:
        return 0.0

    # Se inicializa una lista para almacenar los valores de Average Precision (AP) para cada clase.
    ap_values: list[float] = []
    # Se itera sobre cada clase presente en el ground truth para calcular el AP correspondiente.
    for class_id in class_ids:
        # Se construye un diccionario que contiene las cajas de verdad (ground truth) para la clase actual, agrupadas por imagen.
        gt_for_class: dict[str, list[list[float]]] = {}
        # Se inicializa un contador para el número total de cajas de verdad para la clase actual.
        total_gt = 0
        # Se itera sobre cada imagen y sus etiquetas de ground truth para extraer las cajas correspondientes a la clase actual.
        for image_key, labels in gt_by_image.items():
            # Se filtran las cajas de verdad para la clase actual y se agregan al diccionario gt_for_class.
            class_boxes = [box for cls, box in labels if cls == class_id]
            # Si hay cajas de verdad para la clase actual en la imagen.
            if class_boxes:
                # Se agregan las cajas de verdad al diccionario gt_for_class.
                gt_for_class[image_key] = class_boxes
                # Se actualiza el contador total_gt sumando la cantidad de cajas de verdad para la clase actual en la imagen.
                total_gt += len(class_boxes)
        # Si no hay cajas de verdad para la clase actual, se omite el cálculo del AP para esa clase.
        if total_gt == 0:
            continue

        # Se inicializa un diccionario para realizar un seguimiento de las cajas de verdad que ya han sido emparejadas con predicciones.
        matched = {image_key: [False] * len(boxes) for image_key, boxes in gt_for_class.items()}
        # Se construye una lista de predicciones para la clase actual, que contiene tuplas de (imagen, confianza, caja) para todas las predicciones de esa clase.
        class_predictions: list[tuple[str, float, list[float]]] = []
        # Se itera sobre cada imagen y las predicciones:
        for image_key, predictions in predictions_by_image.items():
            # Se itera sobre cada predicción en la imagen:
            for pred_cls, conf, box in predictions:
                # Si la clase de la predicción coincide con la clase actual, se agrega a la lista de predicciones de la clase.
                if pred_cls == class_id:
                    # Se agrega la predicción a la lista de predicciones de la clase como una tupla (imagen, confianza, caja).
                    class_predictions.append((image_key, conf, box))

        # Se ordenan las predicciones de la clase por confianza en orden descendente para evaluar primero las predicciones más confiables.
        class_predictions.sort(key=lambda item: item[1], reverse=True)
        # Si no hay predicciones para la clase actual, se agrega un valor de AP de 0.0 a la lista de valores de AP y se continúa con la siguiente clase.
        if not class_predictions:
            ap_values.append(0.0) # Se agrega un valor de AP de 0.0 a la lista de valores de AP para la clase actual.
            continue # Se omite el cálculo del AP para la clase actual y se pasa a la siguiente clase.

        # Se inicializan arreglos para realizar un seguimiento de los verdaderos positivos y falsos positivos para las predicciones de la clase actual.
        # Esto significa que se marcará si una predicción es un verdadero positivo (1) o un falso positivo (0) en función de si coincide con una caja de verdad.
        true_positives = np.zeros(len(class_predictions))
        false_positives = np.zeros(len(class_predictions))

        # Se itera sobre cada predicción de la clase actual, obteniendo el índice, la clave de la imagen, la confianza y la caja predicha.
        for index, (image_key, _conf, predicted_box) in enumerate(class_predictions):
            # Se obtienen las cajas de verdad para la clase actual en la imagen correspondiente.
            gt_boxes = gt_for_class.get(image_key, [])
            # Se inicializa la mejor IoU y el índice de la mejor caja de verdad para realizar un seguimiento de la coincidencia más cercana.
            best_iou = 0.0
            best_gt_index = -1
            # Se itera sobre cada caja de verdad en la imagen para calcular el IoU con la caja predicha.
            for gt_index, gt_box in enumerate(gt_boxes):
                # Se calcula el IoU entre la caja predicha y la caja de verdad actual.
                iou = compute_iou(predicted_box, gt_box)
                # Se actualiza la mejor IoU y el índice de la mejor caja de verdad si se encuentra un IoU mayor.
                if iou > best_iou:
                    best_iou = iou
                    best_gt_index = gt_index
            # Si el mejor IoU es mayor o igual a 0.5, hay una caja de verdad correspondiente y esa caja de verdad aún no ha sido emparejada.
            if best_iou >= 0.5 and best_gt_index >= 0 and not matched[image_key][best_gt_index]:
                true_positives[index] = 1 # Se marca la predicción como un verdero positivo.
                matched[image_key][best_gt_index] = True
            # En caso contrario, la predicción se considera un falso positivo.
            else:
                false_positives[index] = 1

        # Se calculan los verdaderos positivos acumulativos y los falsos positivos acumulativos.
        cumulative_tp = np.cumsum(true_positives)
        cumulative_fp = np.cumsum(false_positives)
        # Se calculan los valores de recall y precision para las predicciones de la clase actual.
        recalls = cumulative_tp / max(total_gt, 1)
        precisions = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-9)
        # Se calcula el Average Precision (AP) para la clase actual utilizando los valores de recall y precision.
        ap_values.append(compute_average_precision(recalls, precisions))

    # Se devuelve el mAP@0.5 como el promedio de los valores de AP para todas las clases. Si no hay valores de AP, se devuelve 0.0.
    return float(np.mean(ap_values)) if ap_values else 0.0


# Función para evaluar una condición de transformación en un modelo YOLO y calcular el mAP@0.5.
# Devuelve el valor de mAP@0.5 como un flotante.
def evaluate_condition(
    model: YOLO,
    image_paths: list[Path],
    condition: ConditionSpec,
    imgsz: int,
    device: str,
) -> float:
    predictions_by_image: dict[str, list[tuple[int, float, list[float]]]] = {} # Se inicializa un diccionario para almacenar las predicciones por imagen.
    gt_by_image: dict[str, list[tuple[int, list[float]]]] = {} # Se inicializa un diccionario para almacenar las cajas de verdad por imagen.

    # Se itera sobre cada ruta de imagen proporcionada para evaluar la condición.
    for image_path in image_paths:
        # Se carga la imagen y sus etiquetas YOLO correspondientes desde el archivo de imagen.
        image, labels = load_image_and_labels(image_path)
        # Se aplica la condición de transformación a la imagen y las etiquetas.
        transformed_image, transformed_labels = apply_condition(image, labels, condition)
        # Se obtienen las dimensiones de la imagen transformada (ancho y alto).
        image_width, image_height = transformed_image.size
        # Se convierten las etiquetas transformadas a coordenadas de caja delimitadora (x1, y1, x2, y2) y se almacenan en el diccionario gt_by_image.
        gt_by_image[str(image_path)] = [
            yolo_label_to_xyxy(label, image_width, image_height) for label in transformed_labels
        ]
        # Se realiza la predicción utilizando el modelo YOLO en la imagen transformada.
        results = model.predict(
            np.asarray(transformed_image),
            imgsz=imgsz,
            device=device,
            batch=1,
            conf=0.001,
            verbose=False,
        )
        # Se convierten los resultados de predicción a un formato de predicciones y se almacenan en el diccionario predictions_by_image.
        predictions_by_image[str(image_path)] = result_boxes_to_predictions(results[0]) if results else []

    # Se calcula y devuelve el mAP@0.5 utilizando las predicciones y las cajas de verdad almacenadas en los diccionarios.
    return compute_map50(predictions_by_image, gt_by_image)



# Función para medir la latencia y los FPS de un modelo YOLO al evaluar un set de imágenes bajo una condición de transformación específica.
# Devuelve la latencia y los FPS.
def measure_condition_latency_fps(
    model: YOLO,
    image_paths: list[Path],
    condition: ConditionSpec,
    imgsz: int,
    batch: int,
    device: str,
    warmup: int,
) -> tuple[float, float]: #
    # Se preparan las imágenes aplicando la condición de transformación a cada imagen y convirtiéndolas a arreglos NumPy.
    prepared_images = [np.asarray(apply_condition(*load_image_and_labels(path), condition)[0]) for path in image_paths]
    # Se seleccionan las imágenes de calentamiento (warmup) para realizar predicciones iniciales antes de medir la latencia y los FPS.
    warmup_images = prepared_images[: max(1, min(warmup, len(prepared_images)))]

    # Para cada imagen en las imágenes de calentamiento, se realiza una predicción utilizando el modelo YOLO para "calentar" el modelo antes de medir la latencia y los FPS.
    for image in warmup_images:
        model.predict(image, imgsz=imgsz, device=device, batch=1, verbose=False)
    sync_if_cuda(device) # Si se está utilizando un dispositivo CUDA, se sincroniza para asegurarse de que todas las operaciones pendientes se completen antes de medir la latencia y los FPS.

    # Se empieza a medir el tiempo de ejecución para calcular la latencia y los FPS.
    start = time.perf_counter()
    # Se itera sobre las imágenes preparadas en lotes (batch) y se realiza la predicción utilizando el modelo YOLO.
    for index in range(0, len(prepared_images), batch):
        batch_images = prepared_images[index : index + batch]
        model.predict(batch_images, imgsz=imgsz, device=device, batch=batch, verbose=False)
    # Se sincroniza nuevamente si se está utilizando un dispositivo CUDA para asegurarse de que todas las operaciones pendientes se completen antes de calcular la latencia y los FPS.
    sync_if_cuda(device)
    # Se calcula el tiempo transcurrido desde el inicio de la medición.
    elapsed = time.perf_counter() - start
    # Se calcula la latencia promedio en milisegundos.
    latency_ms = (elapsed / len(prepared_images)) * 1000
    # Se calcula los FPS (fotogramas por segundo) como la cantidad de imágenes procesadas dividida
    fps = len(prepared_images) / elapsed
    # Se devuelve la latencia promedio en milisegundos y los FPS como una tupla.
    return latency_ms, fps


# Función para guardar muestras de predicciones de un modelo YOLO bajo una condición de transformación específica.
def save_condition_prediction_samples(
    weights: str,
    image_paths: list[Path],
    condition: ConditionSpec,
    imgsz: int,
    device: str,
    sample_every: int,
    output_dir: Path,
) -> int:
    # Si sample_every es menor que 1, se genera un error de valor.
    if sample_every < 1:
        raise ValueError("sample_every debe ser mayor o igual que 1.")


    selected_paths = image_paths[::sample_every] # Se seleccionan las rutas de imagen para guardar predicciones cada sample_every imágenes.
    # Si no hay rutas seleccionadas, se devuelve 0 indicando que no se guardaron predicciones.
    if not selected_paths:
        return 0

    # Se crea un directorio para guardar las predicciones, utilizando el nombre de la condición y el nombre del archivo de pesos del modelo.
    prediction_dir = output_dir / "predicciones" / slugify(condition.name) / slugify(Path(weights).name)
    prediction_dir.mkdir(parents=True, exist_ok=True)
    # Se carga el modelo YOLO utilizando los pesos proporcionados.
    model = YOLO(weights)
    # Se inicializa un contador para llevar un registro de la cantidad de predicciones guardadas.
    saved_count = 0

    # Se itera sobre las rutas de imagen seleccionadas:
    for image_path in selected_paths:
        # Se carga la imagen y sus etiquetas YOLO correspondientes desde el archivo de imagen.
        image, labels = load_image_and_labels(image_path)
        # Se aplica la condición de transformación a la imagen y las etiquetas.
        transformed_image, _labels = apply_condition(image, labels, condition)
        # Se realiza la predicción utilizando el modelo YOLO en la imagen transformada.
        results = model.predict(
            np.asarray(transformed_image),
            imgsz=imgsz,
            device=device,
            batch=1,
            conf=0.001,
            verbose=False,
        )
        # Si no hay resultados de predicción, se omite la imagen actual y se continúa con la siguiente.
        if not results:
            continue

        # Se obtiene el primer resultado de predicción (se espera un solo resultado por imagen).
        result = results[0]
        # Se construyen las rutas de salida para guardar la imagen con las predicciones y el archivo de texto con las etiquetas correspondientes.
        output_path = prediction_dir / f"{saved_count + 1:04d}_{image_path.stem}.jpg"
        # Se construye la ruta de salida para el archivo de texto que contendrá las etiquetas correspondientes a las predicciones.
        txt_output_path = prediction_dir / f"{saved_count + 1:04d}_{image_path.stem}.txt"
        # Se guarda la imagen con las predicciones utilizando la función plot() del resultado de predicción y se guarda en la ruta de salida especificada.
        plt.imsave(output_path, result.plot())

        # Se construye una lista de líneas de texto que representan las etiquetas correspondientes a las predicciones.
        label_lines: list[str] = []
        # Se obtiene el atributo "boxes" del resultado de predicción, que contiene las cajas delimitadoras predichas.
        boxes = getattr(result, "boxes", None)
        # Si hay cajas delimitadoras predichas:
        if boxes is not None and len(boxes) > 0:
            # Se extraen las coordenadas de las cajas delimitadoras en formato (x_centro, y_centro, ancho, alto) normalizado.
            xywhn = boxes.xywhn.cpu().tolist()
            # Se convierten las clases y las confianzas a listas de Python.
            classes = boxes.cls.cpu().tolist()
            # Se convierten las confianzas a listas de Python.
            confidences = boxes.conf.cpu().tolist()
            # Se itera sobre las clases, coordenadas de cajas delimitadoras y confianzas:
            for cls, (x_center, y_center, width, height), conf in zip(classes, xywhn, confidences):
                # Se agrega una línea de etiqueta en formato YOLO (clase, x_centro, y_centro, ancho, alto, confianza) a la lista de líneas de etiquetas.
                label_lines.append(f"{int(cls)} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f} {conf:.6f}")
        # Se guarda el archivo de texto con las etiquetas correspondientes en la ruta de salida.
        txt_output_path.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
        # Se incrementa el contador de predicciones guardadas.
        saved_count += 1

    # Se devuelve la cantidad de predicciones guardadas.
    return saved_count



# Función para realizar el benchmark de una condición de transformación en un modelo YOLO y devolver los resultados del benchmark.
def benchmark_condition(
    weights: str,
    condition: ConditionSpec,
    image_paths: list[Path],
    imgsz: int,
    batch: int,
    device: str,
    warmup: int,
) -> TransformBenchmarkResult:
    # Print del nombre de la transformación que se está evaluando.
    print(f"\n[CONDICION] {condition.name}")
    # Se carga el modelo YOLO utilizando los pesos proporcionados.
    model = YOLO(weights)
    # Se evalúa la condición de transformación en el modelo y se calcula el mAP@0.5.
    map50 = evaluate_condition(model, image_paths, condition, imgsz, device)
    # Se mide la latencia y los FPS del modelo al evaluar la condición de transformación.
    latency_ms, fps = measure_condition_latency_fps(model, image_paths, condition, imgsz, batch, device, warmup)
    # Se construye una descripción de las transformaciones aplicadas en la condición.
    transformations = build_transform_descriptor(condition.rotate_degrees, condition.color_transform)
    # Se devuelve un objeto TransformBenchmarkResult que contiene los resultados del benchmark para la condición evaluada.
    return TransformBenchmarkResult(
        condition=condition.name,
        transformations=transformations,
        map50=map50,
        fps=fps,
        latency_ms=latency_ms,
    )



# Función para guardar los resultados del benchmark de transformaciones.
def save_results(results: list[TransformBenchmarkResult], output_dir: Path, metadata: dict[str, object]) -> None:
    # Se crea el directorio de salida si no existe, incluyendo todos los directorios padres necesarios.
    output_dir.mkdir(parents=True, exist_ok=True)
    # Se convierte la lista de resultados en un DataFrame de pandas y se ordena por la columna "condition".
    df = pd.DataFrame([result.__dict__ for result in results]).sort_values(["condition"])
    # Se guarda el DataFrame en un archivo CSV en el directorio de salida, sin incluir el índice.
    df.to_csv(output_dir / "resultados_transform.csv", index=False)

    # Se guarda un archivo de texto con los resultados del benchmark, incluyendo metadatos y los resultados en formato tabular.
    with (output_dir / "resultados_transform.txt").open("w", encoding="utf-8") as output_file:
        output_file.write("Experimento 4 - Benchmark de transformaciones\n")
        output_file.write(f"Metadatos: {json.dumps(metadata, ensure_ascii=False)}\n")
        output_file.write("Condicion\tTransformaciones\tmAP@0.5\tFPS\tLatencia media (ms)\n")
        # Se itera sobre cada fila del DataFrame y se escribe en el archivo de texto los resultados del benchmark para cada condición.
        for row in df.itertuples(index=False):
            # Se escribe una línea en el archivo de texto con los resultados del benchmark para la condición actual, incluyendo el nombre de la condición, las transformaciones aplicadas, el mAP@0.5, los FPS y la latencia.
            output_file.write(
                f"{row.condition}\t{row.transformations}\t{row.map50:.4f}\t{row.fps:.2f}\t{row.latency_ms:.2f}\n"
            )

    # Se guarda un archivo JSON con los metadatos del benchmark en el directorio de salida
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Se crea una gráfica de dispersión que muestra la relación entre los FPS y el mAP@0.5 para cada condición evaluada
    plt.figure(figsize=(9, 5))
    for _, row in df.iterrows():
        plt.scatter(row["fps"], row["map50"], s=90)
        plt.annotate(row["condition"], (row["fps"], row["map50"]), xytext=(6, 6), textcoords="offset points")
    plt.xlabel("FPS")
    plt.ylabel("mAP@0.5")
    plt.title("Experimento 4 - Original vs transformado")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_dir / "grafica_fps_vs_map50_transform.png", dpi=180) # Se guarda la gráfica en el directorio de salida


# Función principal
def main() -> None:
    output_dir: Path | None = None # Se inicializa la variable output_dir como None
    execution_log: list[dict[str, object]] = [] # Se inicializa una lista para almacenar los eventos de ejecución que se registrarán.
    try:
        # Se parsean los argumentos de la línea de comandos utilizando la función parse_args() y se resuelven las rutas de los directorios y archivos necesarios
        args = parse_args()
        # Se resuelve la ruta del directorio del proyecto.
        project_dir = args.project_dir.resolve()
        # Se construye la ruta del directorio de datos sin procesar (raw_dir).
        raw_dir = project_dir / "data" / "coco_raw"
        # Se construye la ruta del directorio del conjunto de datos preparado para la evaluación.
        dataset_dir = project_dir / "data" / f"coco_subset_{args.subset_size}"
        # Se construye el nombre de la ejecución (run_name) utilizando la función build_run_name() y los argumentos proporcionados.
        run_name = build_run_name(args)
        # Se construye la ruta del directorio de salida para los resultados del benchmark de transformaciones.
        output_dir = project_dir.parent / "resultados" / "transform" / run_name
        # Se registra un evento de ejecución indicando el inicio del benchmark de transformaciones.
        log_execution_event(
            execution_log,
            "info",
            "run_started",
            "Inicio del benchmark de transformaciones.",
            run_name=run_name,
            output_dir=str(output_dir),
        )

        # Se prepara el conjunto de datos para la evaluación.
        data_yaml, image_paths, dataset_mode = prepare_evaluation_dataset(
            raw_dir=raw_dir,
            dataset_dir=dataset_dir,
            subset_size=args.subset_size,
            download=args.download_coco,
            copy_images=args.copy_images,
            overwrite=args.overwrite_subset,
            data_yaml_arg=args.data,
        )
        # Se registra un evento de ejecución indicando que el conjunto de datos ha sido preparado para la evaluación.
        log_execution_event(
            execution_log,
            "info",
            "dataset_selected",
            "Dataset preparado para la evaluación.",
            dataset_mode=dataset_mode,
            data_yaml=str(data_yaml),
            image_count=len(image_paths),
        )

        # Se determina el directorio de exportación para los modelos
        export_output_dir = args.export_output_dir.resolve() if args.export_output_dir is not None else project_dir / "exports"
        # Se inicializa una lista para almacenar los modelos que no se pudieron resolver.
        failed_models: list[dict[str, str]] = []
        # Se resuelven las rutas de los modelos solicitados utilizando la función resolve_requested_model_paths().
        resolved_models = resolve_requested_model_paths(
            models=[args.model],
            project_dir=project_dir,
            output_dir=export_output_dir,
            requested_precision=args.export_precision,
            imgsz=args.imgsz,
            device=args.device,
            data_yaml=data_yaml,
            failed_models=failed_models,
            execution_log=execution_log,
        )
        # Si no se pudieron resolver modelos, se lanza un error indicando que no se pudo resolver el modelo solicitado.
        if not resolved_models:
            raise RuntimeError("No se pudo resolver el modelo solicitado.")
        # En caso contrario, se toma el primer modelo resuelto de la lista para su uso en la evaluación.
        resolved_model = resolved_models[0]

        # Se construyen las condiciones de transformación a evaluar (rotación y transformación de color)
        conditions = build_conditions(args)
        # Se inicializa una lista para almacenar los resultados del benchmark de transformaciones.
        results: list[TransformBenchmarkResult] = []
        # Se inicializa un diccionario para llevar un registro de la cantidad de muestras de predicciones guardadas por condición.
        prediction_samples_saved: dict[str, int] = {}
        # Para cada transformación:
        for condition in conditions:
            # Se registra un evento de ejecución indicando el inicio de la evaluación de la condición actual.
            log_execution_event(
                execution_log,
                "info",
                "condition_started",
                "Inicio de la evaluación de una condición.",
                condition=condition.name,
                transformations=condition.color_transform,
                rotate_degrees=condition.rotate_degrees,
            )
            # Se realiza el benchmark de la condición actual y se obtienen los resultados.
            result = benchmark_condition(
                weights=resolved_model,
                condition=condition,
                image_paths=image_paths,
                imgsz=args.imgsz,
                batch=args.batch,
                device=args.device,
                warmup=args.warmup,
            )
            # Se agrega el resultado del benchmark a la lista de resultados.
            results.append(result)
            # Se registra un evento de ejecución indicando que la condición se evaluó correctamente y se incluyen los resultados del benchmark.
            log_execution_event(
                execution_log,
                "info",
                "condition_success",
                "Condición evaluada correctamente.",
                condition=condition.name,
                transformations=result.transformations,
                map50=result.map50,
                fps=result.fps,
                latency_ms=result.latency_ms,
            )
            # Si se especifica que se deben guardar las predicciones:
            if args.save_predictions:
                # Se guardan las muestras de predicciones para la condición actual.
                saved_count = save_condition_prediction_samples(
                    weights=resolved_model,
                    image_paths=image_paths,
                    condition=condition,
                    imgsz=args.imgsz,
                    device=args.device,
                    sample_every=args.prediction_save_every,
                    output_dir=output_dir,
                )
                # Se registra un evento de ejecución indicando que se guardaron las muestras de predicciones para la condición actual.
                prediction_samples_saved[condition.name] = saved_count

        # Se construye un diccionario de metadatos que contiene información sobre la ejecución del benchmark.
        metadata = {
            "model": resolved_model,
            "model_requested": args.model,
            "export_precision": args.export_precision,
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
            "conditions": [
                {
                    "name": condition.name,
                    "rotate_degrees": condition.rotate_degrees,
                    "color_transform": condition.color_transform,
                }
                # Para cada transformación
                for condition in conditions
            ],
            "save_predictions": args.save_predictions,
            "prediction_save_every": args.prediction_save_every,
            "prediction_samples_saved": prediction_samples_saved,
            "failed_models": failed_models,
        }
        # Se guardan los resultados en la carpeta de salida
        save_results(results, output_dir, metadata)
        # Se regista un log de que los datos fueron guardados.
        log_execution_event(
            execution_log,
            "info",
            "results_saved",
            "Resultados y metadatos guardados en disco.",
            output_dir=str(output_dir),
        )
        print(f"\n[FIN] Resultados guardados en: {output_dir}")
    # En caso de error:
    except Exception as exc:
        # Si el directorio de salida no está vacío
        if output_dir is not None:
            # Se registra un log indicando que se produjo un error.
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
            log_execution_event(execution_log, "info", "run_finished", "Fin de la ejecución.")
            write_execution_log(output_dir, execution_log)


if __name__ == "__main__":
    main()
