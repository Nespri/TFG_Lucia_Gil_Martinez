from __future__ import annotations

import math

from PIL import Image # PIL se usa para abrir y modificar formatos de archivo de imagen diferentes.

# Función para rotar una imagen alrededor de su centro manteniendo el mismo lienzo.
def rotate_image(image: Image.Image, degrees: float) -> Image.Image:
    """Rota la imagen sobre su centro manteniendo el mismo lienzo."""

    return image.convert("RGB").rotate(degrees, resample=Image.BILINEAR, expand=False) # Se convierte la imagen a RGB y se rota sin expandir el lienzo.


# Función para rotar etiquetas YOLO alrededor del centro de la imagen y devolver.
# NOTA: Es necesario rotar las etiquetas YOLO después de rotar la imagen para mantener la coherencia entre la imagen y sus etiquetas.
# Un AABB (Axis-Aligned Bounding Box) es un rectángulo que rodea un objeto y está alineado con los ejes de coordenadas.
def rotate_yolo_labels(
    labels: list[tuple[int, float, float, float, float]], # Lista de etiquetas YOLO en formato (clase, x_centro, y_centro, ancho, alto) normalizadas entre 0 y 1.
    degrees: float, # Grados de rotación
) -> list[tuple[int, float, float, float, float]]: # Devuelve una lista de etiquetas YOLO rotadas en el mismo formato.
    """Rota etiquetas YOLO alrededor del centro de la imagen y devuelve un AABB."""

    # Convertir grados a radianes y calcular coseno y seno
    radians = math.radians(degrees)
    cos_theta = math.cos(radians)
    sin_theta = math.sin(radians)
    rotated_labels: list[tuple[int, float, float, float, float]] = [] # Lista para almacenar las etiquetas rotadas

    # Iterar sobre cada etiqueta y calcular las nuevas coordenadas de la caja delimitadora
    for cls, x_center, y_center, width, height in labels:
        # Calcular la mitad del ancho y la mitad de la altura para obtener las esquinas de la caja delimitadora
        half_w = width / 2
        half_h = height / 2
        # Calcular las coordenadas de las esquinas de la caja delimitadora antes de la rotación
        corners = [
            (x_center - half_w, y_center - half_h),
            (x_center + half_w, y_center - half_h),
            (x_center + half_w, y_center + half_h),
            (x_center - half_w, y_center + half_h),
        ]
        # Rotar cada esquina alrededor del centro de la imagen (0.5, 0.5) usando la matriz de rotación
        rotated_corners: list[tuple[float, float]] = []
        # Para cada esquina, se desplaza el punto al origen, se aplica la rotación y luego se desplaza de nuevo al centro de la imagen.
        for x_coord, y_coord in corners:
            x_shifted = x_coord - 0.5 # Desplazar el punto al origen (0,0) para rotar alrededor del centro de la imagen
            y_shifted = y_coord - 0.5 # Desplazar el punto al origen (0,0) para rotar alrededor del centro de la imagen
            rotated_x = (x_shifted * cos_theta) - (y_shifted * sin_theta) + 0.5 # Aplicar la rotación y desplazar de nuevo al centro de la imagen
            rotated_y = (x_shifted * sin_theta) + (y_shifted * cos_theta) + 0.5 # Aplicar la rotación y desplazar de nuevo al centro de la imagen
            rotated_corners.append((rotated_x, rotated_y)) # Agregar las coordenadas rotadas a la lista de esquinas rotadas

        # Calcular el AABB (Axis-Aligned Bounding Box) de las esquinas rotadas y asegurarse de que estén dentro del rango [0, 1]
        xs = [min(max(x_coord, 0.0), 1.0) for x_coord, _ in rotated_corners]
        ys = [min(max(y_coord, 0.0), 1.0) for _, y_coord in rotated_corners]

        # Calcular el ancho y alto del AABB rotado
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        rotated_width = max_x - min_x
        rotated_height = max_y - min_y

        # Si el ancho o alto del AABB rotado es menor o igual a cero, se omite la etiqueta.
        if rotated_width <= 0 or rotated_height <= 0:
            continue

        # En caso contrario, se agrega la etiqueta rotada a la lista de etiquetas rotadas.
        rotated_labels.append(
            (
                cls,
                min_x + rotated_width / 2,
                min_y + rotated_height / 2,
                rotated_width,
                rotated_height,
            )
        )

    return rotated_labels # Se devuelve la lista de etiquetas rotadas en formato YOLO.
