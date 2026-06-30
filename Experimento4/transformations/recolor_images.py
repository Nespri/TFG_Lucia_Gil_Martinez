from __future__ import annotations

from PIL import Image, ImageOps # PIL se usa para abrir y modificar formatos de archivo de imagen diferentes.

# Diccionario de superposiciones de color predefinidas con sus valores RGB y alfa.
COLOR_OVERLAYS: dict[str, tuple[tuple[int, int, int], float]] = {
    "warm": ((255, 160, 90), 0.18),
    "cool": ((90, 150, 255), 0.18),
    "green_tint": ((90, 220, 120), 0.2),
    "red_tint": ((230, 90, 90), 0.2),
    "blue_tint": ((90, 130, 255), 0.2),
}

# Función para aplicar una transformación cromática a una imagen RGB.
def apply_color_transform(image: Image.Image, mode: str) -> Image.Image:
    """Aplica una transformación cromática predefinida a una imagen RGB."""

    # Convierte la imagen a RGB si no lo está.
    image = image.convert("RGB")
    # Si el modo es "grayscale", se convierte la imagen a escala de grises y luego se vuelve a convertir a RGB.
    if mode == "grayscale":
        return ImageOps.grayscale(image).convert("RGB") # Se devuelve la imagen en gris formato RGB
    # Si se especifica un modo que no está en el diccionario de superposiciones de color, se lanza un error.
    if mode not in COLOR_OVERLAYS:
        raise ValueError(f"Modo de recolor no soportado: {mode}")

    # EN caso de que el modo sea válido, se obtiene el color y el valor alfa de la superposición correspondiente.
    color, alpha = COLOR_OVERLAYS[mode]
    overlay = Image.new("RGB", image.size, color) # Se crea una nueva imagen del mismo tamaño que la original, rellena con el color especificado.
    return Image.blend(image, overlay, alpha) # Se mezclan la imagen original y la superposición de color usando el valor alfa especificado y se devuelve la imagen.
