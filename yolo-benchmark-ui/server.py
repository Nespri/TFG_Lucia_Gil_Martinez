#!/usr/bin/env python3
from __future__ import annotations

import cgi
import json
import os
import re
import signal
import subprocess
import sys
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


UI_DIR = Path(__file__).resolve().parent # El directorio donde se encuentra este script, que también contiene los archivos estáticos del UI
TFG_DIR = UI_DIR.parent # El directorio padre del UI, que se asume es la raíz del proyecto donde están los scripts de benchmark y otros recursos
RUNS_DIR = UI_DIR / "runs" # Un subdirectorio dentro del UI para almacenar los resultados de las ejecuciones de benchmark, cada ejecución tendrá su propio subdirectorio con un UUID
MPLCONFIG_DIR = UI_DIR / ".matplotlib" # Un subdirectorio para la configuración de Matplotlib, esto es importante para evitar problemas al generar gráficos en entornos sin una interfaz gráfica (como servidores o contenedores Docker)

BENCHMARK_SCRIPT = TFG_DIR / "Experimentos_1_y_2" / "benchmark_modelos_expanded.py" # El script principal que se ejecutará para realizar los benchmarks
RESOLUTION_SCRIPT = TFG_DIR / "Experimento3" / "benchmark_resoluciones.py" # El script para el experimento de resolución, que se ejecutará cuando el usuario seleccione esa opción en el UI
TRANSFORM_SCRIPT = TFG_DIR / "Experimento4" / "benchmark_transformaciones.py"
# El ejecutable de Python se determina buscando en posibles entornos virtuales dentro del proyecto (como .venv o venv) y si no se encuentra ninguno, se usa el mismo Python que está ejecutando este servidor
PYTHON_EXECUTABLE = next(
    (
        path
        for path in [
            TFG_DIR / ".venv" / "bin" / "python",
            TFG_DIR / "venv" / "bin" / "python",
        ]
        if path.exists()
    ),
    Path(sys.executable),
)

# Los patrones para resolver los modelos base de YOLO según su versión y tamaño
BASE_MODEL_PATTERNS = {
    "YOLO v8": "yolov8{size}.pt",
    "YOLO 11": "yolo11{size}.pt",
    "YOLO 26": "yolo26{size}.pt",
}

# Las extensiones adicionales que el usuario puede seleccionar para generar modelos convertidos, mapeando la etiqueta de la UI a la extensión real del archivo
EXTENSION_SUFFIXES = {
    ".onnx": ".onnx",
    ".torchscript": ".torchscript",
    ".xml (OpenVINO)": ".xml",
    ".engine (TensorRT)": ".engine",
}

# Si el usuario no especifica tamaños de modelo, se asume que quiere el tamaño "n" (nano) por defecto, que es el más pequeño y rápido para pruebas iniciales
DEFAULT_MODEL_SIZES = ["n"]
JOBS: dict[str, dict[str, Any]] = {}


# Clase de manejador de solicitudes HTTP para agregar endpoints personalizados para ejecutar benchmarks y consultar su estado
class BenchmarkRequestHandler(SimpleHTTPRequestHandler):
    # Se sobrescribe el method end_headers para agregar encabezados de control de caché a todas las respuestas, evitando que el navegador almacene en caché
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0") # Se envía el encabezado Cache-Control para indicar al navegador que no almacene en caché la respuesta y que siempre solicite la información más reciente del servidor
        self.send_header("Pragma", "no-cache") # Se envía el encabezado Pragma para compatibilidad con navegadores antiguos, indicando que no se debe almacenar en caché la respuesta
        self.send_header("Expires", "0") # Se envía el encabezado Expires con valor 0 para indicar que la respuesta ya ha expirado y no debe ser almacenada en caché
        super().end_headers() # Se llama al method original end_headers de SimpleHTTPRequestHandler para completar el envío de los encabezados de la respuesta HTTP

    # Se sobrescribe el method do_GET para manejar solicitudes a /api/jobs/{jobId} y devolver el estado de la ejecución correspondiente
    # Cuando el cliente consulta el endpoint /api/jobs/{jobId}, se extrae el jobId de la URL y se llama al method send_job_status para enviar una respuesta JSON con el estado de esa ejecución junto con la salida del proceso para mostrar en el UI.
    def do_GET(self) -> None:
        # Si la ruta de la solicitud comienza con /api/jobs/, se asume que el cliente está solicitando el estado de una ejecución específica
        if self.path.startswith("/api/jobs/"):
            self.send_job_status(self.path.rsplit("/", 1)[-1]) # Extrae el jobId de la URL y llama al method send_job_status para enviar la respuesta con el estado de esa ejecución
            return

        super().do_GET() # Para cualquier otra solicitud GET, se maneja normalmente


    # Se sobrescribe el method do_POST para manejar solicitudes a los endpoints para iniciar las ejecuciones de benchmark según la configuración enviada por el cliente
    # Cuando el cliente envía una solicitud POST a /api/run/benchmark, /api/run/resolution o /api/run/transform, se llama al method run_script con el modo correspondiente para procesar la solicitud, ejecutar el script de benchmark y devolver una respuesta JSON con la información de la ejecución iniciada. Además, se maneja un endpoint para cancelar ejecuciones específicas mediante POST a /api/jobs/{jobId}/cancel.
    def do_POST(self) -> None:
        # Se verifica si la ruta de la solicitud coincide con el patrón /api/jobs/{jobId}/cancel para cancelar una ejecución específica
        cancel_match = re.fullmatch(r"/api/jobs/([^/]+)/cancel", self.path)
        # Si coincide, se extrae el jobId de la URL y se llama al method cancel_job para cancelar la ejecución correspondiente
        if cancel_match:
            self.cancel_job(cancel_match.group(1))
            return

        if self.path == "/api/run/benchmark": # Si la ruta de la solicitud es exactamente /api/run/benchmark, iniciar una ejecución de benchmark con los parámetros enviados en el cuerpo de la solicitud
            self.run_script("benchmark") # Llama al method run_script con el modo "benchmark" para procesar la solicitud y ejecutar el script correspondiente
            return

        if self.path == "/api/run/resolution": # Si la ruta de la solicitud es exactamente /api/run/resolution, iniciar una ejecución de resolución con los parámetros enviados en el cuerpo de la solicitud
            self.run_script("resolution") # Llama al method run_script con el modo "resolution" para procesar la solicitud y ejecutar el script correspondiente
            return

        if self.path == "/api/run/transform": # Si la ruta de la solicitud es exactamente /api/run/transform, iniciar una ejecución de transformación con los parámetros enviados en el cuerpo de la solicitud
            self.run_script("transform") # Llama al method run_script con el modo "transform" para procesar la solicitud y ejecutar el script correspondiente
            return

        self.send_json({"error": "Endpoint not found"}, status=404) # Para cualquier otra solicitud POST, se devuelve un error 404 indicando que el endpoint no existe



    # Función para ejecutar el script de correspondiente según el modo especificado
    def run_script(self, mode: str) -> None:
        try:
            config, files, job_dir = self.read_request_payload() # Se procesa la solicitud multipart/form-data, extrae la configuración JSON y guarda los archivos subidos en un directorio específico para la ejecución
            command, cwd = build_command(mode, config, files, job_dir) # Se construye el comando de ejecución del script correspondiente
            stdout_path = job_dir / "stdout.log" # Se define la ruta para guardar la salida estándar del proceso, dentro del directorio de la ejecución
            stderr_path = job_dir / "stderr.log" # Se define la ruta para guardar la salida de error del proceso, dentro del directorio de la ejecución

            with stdout_path.open("wb") as stdout_file, stderr_path.open("wb") as stderr_file: # Se abren los archivos de salida para escribir la salida del proceso
                env = os.environ.copy()
                env["MPLCONFIGDIR"] = str(MPLCONFIG_DIR)
                process = subprocess.Popen(
                    command,
                    cwd=cwd,
                    env=env,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    text=False,
                    start_new_session=True,
                )
            # Se guarda la información del proceso en la variable global JOBS
            JOBS[job_dir.name] = {
                "process": process,
                "stdout": stdout_path,
                "stderr": stderr_path,
                "cancelled": False,
            }

            # Se guarda un archivo command.json dentro del directorio de la ejecución
            (job_dir / "command.json").write_text(
                json.dumps(
                    {
                        "mode": mode,
                        "pid": process.pid,
                        "command": command,
                        "cwd": str(cwd),
                        "stdout": str(stdout_path),
                        "stderr": str(stderr_path),
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            # Se envía una respuesta JSON al cliente con el ID de la ejecución (jobId), el PID del proceso, el comando ejecutado, el directorio de trabajo y las rutas de los archivos de salida estándar y error para que el cliente pueda consultar el estado de la ejecución posteriormente
            self.send_json(
                {
                    "ok": True,
                    "jobId": job_dir.name,
                    "pid": process.pid,
                    "command": command,
                    "cwd": str(cwd),
                    "stdout": str(stdout_path),
                    "stderr": str(stderr_path),
                }
            )
        except Exception as exc:
            self.send_json({"ok": False, "error": str(exc)}, status=400)


    # Función para cancelar una ejecución específica cuando el cliente envía una solicitud POST a /api/jobs/{jobId}/cancel
    def cancel_job(self, job_id: str) -> None:
        job = JOBS.get(job_id) # Se obtiene la información del proceso correspondiente al jobId de la variable global JOBS
        # Si no se encuentra el job
        if job is None:
            self.send_json({"ok": False, "status": "unknown", "error": "Job not found"}, status=404) # Se envía una respuesta JSON indicando que no se encontró la ejecución y se devuelve un error 404
            return # Se termina la ejecución del method cancel_job

        # Si se encuentra el job, se obtiene el proceso asociado a esa ejecución y se verifica si ya terminó
        process = job["process"]
        # Se obtiene el código de retorno del proceso para determinar si ya terminó o sigue corriendo
        return_code = process.poll()
        # Si el proceso ya terminó:
        if return_code is not None:
            status = "cancelled" if job.get("cancelled") else ("finished" if return_code == 0 else "failed") # Se determina el estado de la ejecución según si fue cancelada, terminó correctamente o falló
            # Se envía una respuesta JSON al cliente indicando que la ejecución ya terminó, con el estado correspondiente, el PID del proceso y el código de retorno
            self.send_json(
                {
                    "ok": False,
                    "status": status,
                    "jobId": job_id,
                    "pid": process.pid,
                    "returnCode": return_code,
                    "message": "The job has already finished.",
                },
                status=409, # Se devuelve un error 409 Conflict indicando que la solicitud de cancelación no se puede procesar porque la ejecución ya terminó
            )
            return

        # Si el proceso sigue corriendo, se marca la ejecución como cancelada
        job["cancelled"] = True
        try:
            os.killpg(process.pid, signal.SIGTERM) # Se envía la señal SIGTERM al grupo de procesos del proceso para solicitar su terminación de manera ordenada
        # Si el proceso ya terminó antes de enviar la señal, se ignora el error ProcessLookupError
        except ProcessLookupError:
            pass
        # Si ocurre cualquier otro error al intentar terminar el proceso, se intenta llamar a process.terminate() como último recurso para asegurarse de que el proceso se detenga
        except Exception:
            process.terminate()
        # Se envía una respuesta JSON al cliente indicando que la cancelación de la ejecución fue solicitada, con el estado "cancelling", el PID del proceso y un mensaje informativo
        self.send_json(
            {
                "ok": True,
                "status": "cancelling",
                "jobId": job_id,
                "pid": process.pid,
                "message": "Cancellation requested.",
            }
        )


    # Función para enviar el estado de una ejecución específica al cliente cuando se consulta el endpoint /api/jobs/{jobId}
    def send_job_status(self, job_id: str) -> None:
        job = JOBS.get(job_id) # El job se obtiene de la variable global JOBS usando el jobId extraído de la URL
        # Si no se encuentra el job, se devuelve un error 404 indicando que no se encontró la ejecución
        if job is None:
            self.send_json({"ok": False, "status": "unknown", "error": "Job not found"}, status=404)
            return
        # Si se encuentra el job:
        process = job["process"] # Se obtiene el proceso asociado a esa ejecución
        return_code = process.poll() # Se verifica si el proceso ha terminado y se obtiene su código de retorno (si es None, el proceso sigue corriendo)
        stdout_path = Path(job["stdout"]) # Se obtiene la ruta del archivo de salida estándar para esa ejecución
        stderr_path = Path(job["stderr"]) # Se obtiene la ruta del archivo de salida de error para esa ejecución
        stdout_text = read_text_tail(stdout_path) # Se lee el final del archivo de salida estándar para mostrarlo en el UI
        stderr_text = read_text_tail(stderr_path) # Se lee el final del archivo de salida de error para mostrarlo en el UI

        # Se determina el estado de la ejecución según el código de retorno del proceso
        # Si es None, sigue corriendo
        if return_code is None and job.get("cancelled"):
            status = "cancelling"
        elif return_code is None:
            status = "running"
        elif job.get("cancelled"):
            status = "cancelled"
        # Si es 0, terminó correctamente
        elif return_code == 0:
            status = "finished"
        # En otro caso, acabó con error
        else:
            status = "failed"

        # Se envía una respuesta JSON al cliente con el estado de la ejecución, el PID del proceso, el código de retorno (si ya terminó), las rutas de los archivos de salida y error, el texto del final de esos archivos para mostrar en el UI, y si es posible extraer la ruta de los resultados desde la salida estándar (buscando una línea específica que indique dónde se guardaron los resultados)
        self.send_json(
            {
                "ok": status in {"running", "cancelling", "finished"}, # El campo "ok" se considera True si el proceso sigue vivo, está cancelándose o terminó correctamente
                "status": status, # El estado de la ejecución: "running", "cancelling", "finished", "cancelled" o "failed"
                "jobId": job_id, # El ID de la ejecución consultada
                "pid": process.pid, # El PID del proceso asociado a esa ejecución
                "returnCode": return_code, # El código de retorno del proceso (si ya terminó) o None si sigue corriendo
                "resultPath": extract_result_path(stdout_text), # Se intenta extraer la ruta de los resultados desde la salida estándar buscando una línea que indique dónde se guardaron los resultados
                "stdout": str(stdout_path), # La ruta del archivo de salida estándar para esa ejecución
                "stderr": str(stderr_path), # La ruta del archivo de salida de error para esa ejecución
                "stdoutTail": stdout_text, # El texto del final del archivo de salida estándar para mostrar en el UI
                "stderrTail": stderr_text, # El texto del final del archivo de salida de error para mostrar en el UI
            }
        )


    # Función para leer y procesar el cuerpo de la solicitud POST enviada por el cliente al iniciar una ejecución
    def read_request_payload(self) -> tuple[dict[str, Any], dict[str, list[Path]], Path]:
        content_type = self.headers.get("Content-Type", "") # Se obtiene el encabezado Content-Type de la solicitud para verificar que es multipart/form-data y para extraer los parámetros necesarios
        _, params = cgi.parse_header(content_type)

        # Si el Content-Type no es multipart/form-data, se lanza una excepción indicando que se esperaba ese tipo de solicitud
        if "multipart/form-data" not in content_type:
            raise ValueError("Expected multipart/form-data request.")

        # Se crea un directorio único para esta ejecución usando un UUID, dentro del directorio RUNS_DIR
        job_dir = RUNS_DIR / uuid.uuid4().hex
        upload_dir = job_dir / "uploads" # Dentro del directorio de la ejecución, se crea un subdirectorio "uploads" para guardar los archivos subidos por el cliente
        upload_dir.mkdir(parents=True, exist_ok=True) # Se asegura que el directorio de uploads exista

        # Se procesa el cuerpo de la solicitud usando cgi.FieldStorage
        # cgi.Fieldstorage permite manejar solicitudes multipart/form-data y extraer tanto los campos de texto (como la configuración JSON) como los archivos subidos por el cliente
        form = cgi.FieldStorage(
            fp=self.rfile, # El archivo de entrada de la solicitud HTTP, que contiene el cuerpo de la solicitud
            headers=self.headers, # Los encabezados de la solicitud, necesarios para que cgi.FieldStorage pueda interpretar correctamente el cuerpo multipart/form-data
            environ={
                "REQUEST_METHOD": "POST", # El method de la solicitud, que es POST en este caso
                "CONTENT_TYPE": content_type, # El Content-Type de la solicitud, que es necesario para que cgi.FieldStorage pueda procesar el cuerpo correctamente
                "CONTENT_LENGTH": self.headers.get("Content-Length", "0"), # La longitud del contenido de la solicitud
            },
            keep_blank_values=True, # Se indica a cgi.FieldStorage que mantenga los campos con valores en blanco, para que no los ignore
        )


        if "config" not in form: # Si no se encuentra el campo "config" en el formulario, se lanza una excepción indicando que falta la configuración
            raise ValueError("Missing config payload.")

        # Se extrae la configuración JSON del campo "config" y se convierte a un diccionario de Python usando json.loads
        config = json.loads(form["config"].value)
        files: dict[str, list[Path]] = {} # Un diccionario para almacenar los archivos subidos por el cliente

        for key in form.keys(): # Para cada campo en el formulario
            if key == "config": # Si el campo es "config", se ignora porque ya se procesó como la configuración JSON
                continue

            fields = form[key] if isinstance(form[key], list) else [form[key]] # Se obtiene el campo o campos asociados a esa clave, asegurándose de que sea una lista para manejar múltiples archivos con el mismo nombre de campo
            for field in fields: # Para cada campo (archivo) asociado a esa clave
                if not field.filename: # Si el campo no tiene un nombre de archivo, se ignora porque no es un archivo subido
                    continue
                destination = upload_dir / Path(field.filename).name # Se define la ruta de destino para guardar el archivo subido, dentro del directorio de uploads de esta ejecución
                with destination.open("wb") as output: # Se abre el archivo de destino para escribir en modo binario
                    output.write(field.file.read()) # Se lee el contenido del archivo subido y se escribe en el archivo de destino
                files.setdefault(key, []).append(destination.resolve()) # Se agrega la ruta del archivo guardado al diccionario de archivos bajo la clave correspondiente

        return config, files, job_dir # Se devuelve la configuración extraída, el diccionario de archivos subidos y la ruta del directorio de la ejecución


    # Función para enviar una respuesta JSON al cliente, con el payload convertido a JSON y los encabezados adecuados
    def send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8") # Se convierte el diccionario de payload a una cadena JSON formateada, y luego se codifica a bytes usando UTF-8 para enviarla como cuerpo de la respuesta
        self.send_response(status) # Se envía el código de estado HTTP de la respuesta (por defecto es 200 OK, pero puede ser otro si se especifica)
        self.send_header("Content-Type", "application/json; charset=utf-8") # Se envía el encabezado Content-Type indicando que el cuerpo de la respuesta es JSON con codificación UTF-8
        self.send_header("Content-Length", str(len(body))) # Se envía el encabezado Content-Length con la longitud del cuerpo en bytes, para que el cliente sepa cuánto esperar
        self.end_headers() # Se indica que se han terminado de enviar los encabezados de la respuesta
        self.wfile.write(body) # Se escribe el cuerpo de la respuesta en el flujo de salida de la respuesta HTTP para enviarlo al cliente


# Función para construir el comando de ejecución del script correspondiente según la configuración enviada por el cliente
def build_command(
    mode: str,
    config: dict[str, Any],
    files: dict[str, list[Path]],
    job_dir: Path,
) -> tuple[list[str], Path]:

    # Para el modo "benchmark", se construye el comando específico para ese experimento
    if mode == "benchmark":
        return build_benchmark_command(config, files), BENCHMARK_SCRIPT.parent

    # Para el modo "resolution", se construye el comando específico para ese experimento
    if mode == "resolution":
        return build_resolution_command(config, files, job_dir), RESOLUTION_SCRIPT.parent

    if mode == "transform":
        return build_transform_command(config, files), TRANSFORM_SCRIPT.parent

    raise ValueError(f"Unknown mode: {mode}") # Si el modo no es reconocido, se lanza una excepción indicando que el modo es desconocido



# Función para construir el comando de ejecución del script de benchmark_modelos_expanded.py según la configuración y los archivos enviados por el cliente
def build_benchmark_command(config: dict[str, Any], files: dict[str, list[Path]]) -> list[str]:
    parameters = config.get("parameters", {}) # Se extraen los parámetros comunes de la configuración
    command = [str(PYTHON_EXECUTABLE), str(BENCHMARK_SCRIPT)] # Se inicia el comando con el ejecutable de Python y la ruta al script de benchmark
    models = build_benchmark_models(config, files) # Se construye la lista de modelos a evaluar según la configuración y los archivos subidos por el cliente, resolviendo los modelos base y las extensiones adicionales
    append_list_arg(command, "--models", models) # Se agrega el argumento --models al comando con la lista de modelos construida
    # Se añade el argumento --data sólo si existe un archivo de dataset personalizado
    append_optional_path(
        command,
        "--data",
        prepare_dataset_yaml(first_file(files, "customDataset"), BENCHMARK_SCRIPT.parent), # Si se proporciona un archivo de dataset personalizado, se procesa para resolver rutas relativas y se agrega al comando con el argumento --data.
    )
    append_common_args(command, parameters) # Se agregan los argumentos comunes al comando, como el directorio del proyecto, el tamaño del subconjunto, el dispositivo, y las opciones de descarga y manejo de imágenes según la configuración

    # Se agregan argumentos específicos de Benchmark
    value_args = {
        "--imgsz": parameters.get("imgsz"),
        "--batch": parameters.get("batch"),
        "--warmup": parameters.get("warmup"),
        "--run-name": parameters.get("runName"),
        "--jetson-mode": parameters.get("jetsonMode"),
        "--jetson-clocks": normalize_jetson_clocks(parameters.get("jetsonClocks")),
        "--export-output-dir": parameters.get("exportOutputDir"),
        "--export-precision": config.get("precision"),
        "--prediction-save-every": parameters.get("predictionSaveEvery"),
    }
    append_value_args(command, value_args) # Se agregan los argumentos específicos de benchmark al comando
    # Si se seleccionó la opción de guardar predicciones, se agrega el flag --save-predictions al comando
    if parameters.get("savePredictions"):
        command.append("--save-predictions")
    return command # Se devuelve el comando



# Función para construir el comando de ejecución del script de benchmark_resoluciones.py según la configuración y los archivos enviados por el cliente
def build_resolution_command(
    config: dict[str, Any],
    files: dict[str, list[Path]],
    job_dir: Path,
) -> list[str]:
    parameters = config.get("parameters", {}) # Se extraen los parámetros comunes de la configuración
    command = [str(PYTHON_EXECUTABLE), str(RESOLUTION_SCRIPT)] # Se inicia el comando con el ejecutable de Python y la ruta al script de benchmark de resoluciones
    append_list_arg(command, "--models", build_resolution_models(config, files)) # Se construye la lista de modelos a evaluar para el experimento de resolución según la configuración y los archivos subidos por el cliente, resolviendo los modelos base, y se agrega al comando con el argumento --models
    append_list_arg(command, "--imgsz", build_resolution_values(config, files, job_dir)) # Se construye la lista de resoluciones a evaluar para el experimento de resolución según la configuración y los archivos subidos por el cliente
    append_optional_path(
        command,
        "--data",
        prepare_dataset_yaml(first_file(files, "customDataset"), RESOLUTION_SCRIPT.parent), # Si se proporciona un archivo de dataset personalizado, se procesa para resolver rutas relativas y se agrega al comando con el argumento --data.
    )
    append_common_args(command, parameters) # Se agregan los argumentos comunes al comando
    append_value_args(
        command,
        {
            "--run-name": parameters.get("runName"), # Se agrega el argumento --run-name al comando con el valor del nombre de la ejecución para identificarla posteriormente
            "--jetson-mode": parameters.get("jetsonMode"), # Se agrega el argumento --jetson-mode al comando con el valor de la opción de modo Jetson seleccionada por el usuario
            "--jetson-clocks": normalize_jetson_clocks(parameters.get("jetsonClocks")), # Se agrega el argumento --jetson-clocks al comando con el valor de la opción de configuración de relojes de Jetson, normalizando su valor para que sea compatible con lo que espera el script
            "--prediction-save-every": parameters.get("predictionSaveEvery"),
        },
    )
    if parameters.get("savePredictions"):
        command.append("--save-predictions")

    # El experimento de resolución no tiene argumentos específicos adicionales aparte de los comunes, pero si se quisieran agregar en el futuro, se podrían incluir aquí.
    return command



# Función para construir el comando de ejecución del script de benchmark_transformaciones.py según la configuración y los archivos enviados por el cliente
def build_transform_command(config: dict[str, Any], files: dict[str, list[Path]]) -> list[str]:
    parameters = config.get("parameters", {}) # Se extraen los parámetros comunes de la configuración
    command = [str(PYTHON_EXECUTABLE), str(TRANSFORM_SCRIPT)] # Se inicia el comando con el ejecutable de Python y la ruta al script de benchmark de transformaciones
    command.extend(["--model", build_transform_model(config, files)]) # Se construye la ruta del modelo a evaluar
    # Se añade el argumento --data sólo si existe un archivo de dataset personalizado
    append_optional_path(
        command,
        "--data",
        prepare_dataset_yaml(first_file(files, "customDataset"), TRANSFORM_SCRIPT.parent),
    ) # Si se proporciona un archivo de dataset personalizado, se procesa para resolver rutas relativas y se agrega al comando con el argumento --data.
    append_common_args(command, parameters)
    # Se agregan los argumentos específicos de Transform
    append_value_args(
        command,
        {
            "--imgsz": parameters.get("imgsz"),
            "--batch": parameters.get("batch"),
            "--warmup": parameters.get("warmup"),
            "--run-name": parameters.get("runName"),
            "--jetson-mode": parameters.get("jetsonMode"),
            "--jetson-clocks": normalize_jetson_clocks(parameters.get("jetsonClocks")),
            "--export-output-dir": parameters.get("exportOutputDir"),
            "--export-precision": config.get("precision"),
            "--prediction-save-every": parameters.get("predictionSaveEvery"),
            "--rotate-degrees": parameters.get("rotateDegrees"),
            "--color-transform": parameters.get("colorTransform"),
        },
    )
    # Se agregan los flags de opciones booleanas solo si están habilitados en la configuración
    if parameters.get("savePredictions"):
        command.append("--save-predictions")
    if parameters.get("enableRotate"):
        command.append("--enable-rotate")
    return command



# Función para agregar los argumentos comunes a ambos comandos de benchmark y resolución
def append_common_args(command: list[str], parameters: dict[str, Any]) -> None:
    append_value_args(
        command, # Se agrega el comando
        {
            "--project-dir": parameters.get("projectDir"), # Se agrega el argumento --project-dir al comando
            "--subset-size": parameters.get("subsetSize"), # Se agrega el argumento --subset-size al comando
            "--device": normalize_device(parameters.get("device")), # Se agrega el argumento --device al comando
        },
    )

    # Se agregan los flags de opciones booleanas sólo si están habilitados en la configuración
    for enabled, flag in [
        (parameters.get("downloadCoco"), "--download-coco"),
        (parameters.get("copyImages"), "--copy-images"),
        (parameters.get("overwriteSubset"), "--overwrite-subset"),
    ]:
        if enabled: # Si la opción está habilitada se agrega el flag correspondiente al comando
            command.append(flag)



# Función para construir la lista de modelos a evaluar en Benchmark
def build_benchmark_models(config: dict[str, Any], files: dict[str, list[Path]]) -> list[str]:
    # Se resuelven los modelos base según las etiquetas y tamaños especificados en la configuración
    base_models = resolve_base_models(
        config.get("models", []),
        config.get("modelSizes", []),
        BENCHMARK_SCRIPT.parent, # Se pasa el directorio del script de benchmark como el directorio preferido para resolver los modelos base
    )
    # Se inicia la lista de modelos solicitados con los modelos base resueltos
    requested_models = list(base_models)

    # Se agregan los modelos con extensiones adicionales según las opciones seleccionadas por el usuario
    for extension in config.get("extensions", []):
        suffix = EXTENSION_SUFFIXES.get(extension) # Se obtiene la extensión real del archivo usando el mapeo definido en EXTENSION_SUFFIXES
        # Si la extensión no es reconocida se ignora esa opción
        if suffix is None:
            continue
        # Se agregan a la lista de modelos solicitados los modelos base con la extensión adicional
        requested_models.extend(str(Path(model).with_suffix(suffix)) for model in base_models)

    # Se agregan los modelos personalizados subidos por el usuario, si los hay, a la lista de modelos solicitados
    requested_models.extend(str(path) for path in files.get("customModels", []))
    return unique_values(requested_models) # Se devuelve la lista de modelos solicitados



# Función para construir la lista de modelos a evaluar en Resolution
def build_resolution_models(config: dict[str, Any], files: dict[str, list[Path]]) -> list[str]:
    # Se resuelven los modelos base según las etiquetas y tamaños especificados en la configuración
    models = resolve_base_models(
        config.get("models", []),
        config.get("modelSizes", []),
        RESOLUTION_SCRIPT.parent,
    )
    # Se agregan los modelos personalizados subidos por el usuario, si los hay, a la lista de modelos solicitados
    models.extend(str(path) for path in files.get("customModels", []))
    return unique_values(models) # Se devuelve la lista de modelos solicitados para el experimento de resolución


# Función para construir la ruta del modelo a evaluar en Transform
def build_transform_model(config: dict[str, Any], files: dict[str, list[Path]]) -> str:
    custom_models = [str(path) for path in files.get("customModels", [])] # Se obtiene la lista de modelos personalizados subidos por el usuario y se convierten a cadenas de texto
    # Si hay modelos personalizados, se valida que solo haya uno
    if custom_models:
        if len(custom_models) != 1:
            raise ValueError("Transform solo admite un único modelo custom.")
        return custom_models[0] # Devuelve la ruta del modelo personalizado si se proporcionó uno

    # Si NO hay custom models:
    model_label = config.get("model") # Se obtiene la etiqueta del modelo base seleccionada por el usuario en la configuración
    model_size = config.get("modelSize") # Se obtiene el tamaño del modelo base seleccionado por el usuario en la configuración
    # Si no se proporcionó un modelo base o un tamaño, se lanza una excepción indicando que es obligatorio seleccionar ambos
    if not model_label or not model_size:
        raise ValueError("Debes seleccionar un modelo base y un tamaño para Transform.")

    # Se resuelve la ruta del modelo base según la etiqueta y el tamaño especificados, buscando en el directorio del script de Transform como preferido
    base_model = resolve_base_models([str(model_label)], [str(model_size)], TRANSFORM_SCRIPT.parent)
    if len(base_model) != 1:
        raise ValueError("No se pudo resolver el modelo base de Transform.")
    # Se obtiene la extensión seleccionada por el usuario en la configuración
    extension = config.get("extension")
    # Si se proporcionó una extensión
    if extension:
        suffix = EXTENSION_SUFFIXES.get(str(extension)) # Se obtiene la extensión real del archivo
        # Si la extensión no es soportada, se lanza una excepción indicando que la extensión no es válida para Transform
        if suffix is None:
            raise ValueError(f"Extensión no soportada para Transform: {extension}")
        # Se devuelve la ruta del modelo base con la extensión adicional aplicada
        return str(Path(base_model[0]).with_suffix(suffix))
    return str(base_model[0]) # Se devuelve la ruta del modelo base sin extensión adicional si no se proporcionó ninguna extensión


# Función para construir la lista de resoluciones a evaluar en Resolution
def build_resolution_values(
    config: dict[str, Any],
    files: dict[str, list[Path]],
    job_dir: Path,
) -> list[str]:
    # Se extraen las resoluciones especificadas en la configuración. En la UI, tanto las
    # resoluciones añadidas a mano como las importadas desde un .txt viven en esta lista,
    # que pasa a ser la fuente de verdad para respetar posibles borrados posteriores.
    resolutions = [str(value) for value in config.get("resolutions", []) if str(value).strip()]

    if resolutions: # Si se han especificado resoluciones en la configuración, se devuelve esa lista de resoluciones
        return resolutions
    raise ValueError("Debes seleccionar al menos una resolución para ejecutar el benchmark de resoluciones.")



# Función para resolver los modelos base de YOLO según las etiquetas y tamaños especificados por el usuario
def resolve_base_models(labels: list[str], sizes: list[str], preferred_dir: Path) -> list[str]:
    # Se crea una lista para almacenar los modelos resueltos
    resolved: list[str] = []
    normalized_sizes = [size for size in sizes if size in {"n", "s", "m", "l", "x"}] or DEFAULT_MODEL_SIZES # Se normalizan los tamaños de modelo, filtrando sólo los tamaños válidos

    # Para cada etiqueta de modelo base especificada por el usuario, se busca el patrón correspondiente en BASE_MODEL_PATTERNS
    for label in labels:
        pattern = BASE_MODEL_PATTERNS.get(label)
        # Si no se encuentra un patrón para esa etiqueta, se asume que es una ruta de modelo personalizada y se agrega directamente a la lista de modelos resueltos
        if pattern is None:
            resolved.append(label)
            continue
        # Si se encuentra un patrón, se resuelven los modelos base para cada tamaño especificado usando ese patrón, y se agregan a la lista de modelos resueltos
        for size in normalized_sizes:
            resolved.append(str(resolve_model_file(pattern.format(size=size), preferred_dir)))
    return resolved # Se devuelve la lista de modelos base resueltos



# Función para resolver la ruta de un modelo base buscando en varios directorios posibles
def resolve_model_file(filename: str, preferred_dir: Path) -> Path:
    # Se buscan los modelos base en el directorio del script correspondiente, en el directorio del benchmark, y en el directorio de resolución (en ese orden)
    for directory in [preferred_dir, BENCHMARK_SCRIPT.parent, RESOLUTION_SCRIPT.parent, TRANSFORM_SCRIPT.parent]:
        candidate = directory / filename # Se construye la ruta candidata al modelo base en el directorio actual
        # Si el archivo existe en esa ruta, se devuelve la ruta resuelta a ese archivo
        if candidate.exists():
            return candidate.resolve()
    # Si no se encuentra el archivo en ninguno de los directorios, se devuelve la ruta al archivo en el directorio preferido (aunque no exista)
    return (preferred_dir / filename).resolve()



# Función para agregar argumentos con valores al comando de ejecución, solo si el valor no es None o una cadena vacía
def append_value_args(command: list[str], values: dict[str, Any]) -> None:
    # Para cada par de flag y valor en el diccionario de valores
    for flag, value in values.items():
        # Si el valor es None o una cadena vacía, se omite ese argumento y no se agrega al comando
        if value is None or value == "":
            continue
        # Si el valor es válido, se agrega al comando el flag seguido del valor convertido a cadena
        command.extend([flag, str(value)])



# Función para agregar argumentos que son listas de valores al comando de ejecución
def append_list_arg(command: list[str], flag: str, values: list[str]) -> None:
    if values: # Si la lista de valores no está vacía:
        command.append(flag) # Se agrega el flag al comando
        command.extend(values) # Se agregan los valores de la lista al comando, cada uno como un argumento separado después del flag



# Función para agregar un argumento de ruta al comando de ejecución, solo si la ruta no es None
def append_optional_path(command: list[str], flag: str, value: Path | None) -> None:
    # Si se ha proporcionado una ruta (no es None), se agrega al comando el flag seguido de la ruta convertida a cadena
    if value is not None:
        command.extend([flag, str(value)])



# Función para obtener el primer archivo de una lista de archivos asociados a una clave específica en el diccionario de archivos
def first_file(files: dict[str, list[Path]], key: str) -> Path | None:
    # Se obtiene la lista de archivos asociados a la clave especificada, o una lista vacía si no hay archivos para esa clave
    values = files.get(key, [])
    # Si la lista de archivos no está vacía, se devuelve el primer archivo de la lista o de lo contrario devuelve None
    return values[0] if values else None



# Función para preparar un dataset YAML personalizado subido por el usuario
# NOTA: Esta función sirve para que un dataset.yaml subido desde la interfaz siga funcionando aunque el servidor lo copie a otra carpeta.
# El problema que resuelve es que un YAML puede tener una ruta relativa pero al subirlo, el servidor lo guarda en una carpeta temporal de ejecución.
# Entonces el dataset podría apuntar al sitio equivocado. Esta función revisa la línea path: del YAML y si es una ruta relativa intenta convertirla en una ruta absoluta correcta usando la carpeta del experimento.
def prepare_dataset_yaml(dataset_yaml: Path | None, experiment_dir: Path) -> Path | None:
    # Si no se proporcionó un archivo de dataset:
    if dataset_yaml is None:
        return None # Se devuelve None

    lines = dataset_yaml.read_text(encoding="utf-8").splitlines() # Se lee el contenido del YAML y se divide en líneas
    rewritten_lines: list[str] = [] # Se crea una lista para almacenar las líneas reescritas del YAML
    changed = False # Flag para indicar si se realizaron cambios en las rutas del YAML

    # Se itera sobre las líneas del YAML
    for line in lines:
        stripped = line.strip() # Se limpia la línea
        # Si la línea no comienza con "path:", se agrega tal cual a la lista de líneas reescritas y se continúa con la siguiente línea
        if not stripped.startswith("path:"):
            rewritten_lines.append(line)
            continue

        prefix, value = line.split(":", 1) # Si la línea comienza con "path:", se divide en el prefijo "path" y el valor de la ruta
        raw_path = value.strip().strip("'\"") # Se limpia el valor de la ruta eliminando espacios y comillas
        candidate = Path(raw_path).expanduser() # Se crea un objeto Path a partir del valor de la ruta, expandiendo cualquier tilde para el directorio home

        # Si la ruta es absoluta, se deja tal cual en el YAML y se continúa con la siguiente línea
        if candidate.is_absolute():
            rewritten_lines.append(line) # Se agrega la línea original sin cambios a la lista de líneas reescritas y se continúa con la siguiente línea
            continue

        # Si la ruta es relativa
        experiment_candidate = (experiment_dir / candidate).resolve() # Se construye una ruta candidata relativa al directorio del script y se resuelve a una ruta absoluta
        # Si el archivo existe en la ruta candidata:
        if experiment_candidate.exists():
            rewritten_lines.append(f"{prefix}: {experiment_candidate}") # Se añade al YAML la línea con la ruta resuelta al archivo encontrado
            changed = True # Se marca que se realizaron cambios en el YAML
        # Si no se encuentra el archivo en la ruta candidata, se deja la línea original sin cambios en el YAML
        else:
            rewritten_lines.append(line)

    # Si no se realizaron cambios en las rutas del YAML, se devuelve el archivo original sin crear una copia
    if not changed:
        return dataset_yaml

    # Si se realizaron cambios, se crea un nuevo archivo YAML con las rutas resueltas, añadiendo el sufijo "_resolved" al nombre del archivo original para indicar que es una versión ajustada del YAML
    adjusted_yaml = dataset_yaml.with_name(f"{dataset_yaml.stem}_resolved{dataset_yaml.suffix}")
    # Se escribe el nuevo archivo YAML con las líneas reescritas, asegurándose de usar UTF-8 para la codificación
    adjusted_yaml.write_text("\n".join(rewritten_lines) + "\n", encoding="utf-8")
    return adjusted_yaml # Se devuelve la ruta al nuevo archivo YAML con las rutas ajustadas




# Función para normalizar el valor del dispositivo seleccionado por el usuario, mapeando "CPU" a "cpu" y "GPU" a "0" para que sea compatible con lo que esperan los scripts de benchmark
def normalize_device(value: str | None) -> str | None:
    # Si el valor es "CPU", se devuelve "cpu"
    if value == "CPU":
        return "cpu"
    # Si el valor es "GPU", se devuelve 0
    if value == "GPU":
        return "0"
    return value # Para cualquier otro valor, se devuelve tal cual (incluyendo None)



# Función para normalizar el valor de la configuración de relojes de Jetson
def normalize_jetson_clocks(value: str | None) -> str | None:
    return {
        "enabled": "si",
        "disabled": "no",
    }.get(value or "", value) # Si el valor es "enabled", se devuelve "si", si es "disabled", se devuelve "no" y para cualquier otro valor se devuelve tal cual.



# Función para eliminar valores duplicados de una lista manteniendo el orden original
def unique_values(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values)) # Se crea un diccionario a partir de la lista de valores, lo que elimina los duplicados manteniendo el orden, y luego se convierte de nuevo a una lista



# Función para leer el final de un archivo de texto, limitando la cantidad de caracteres leídos para evitar cargar archivos muy grandes en memoria
def read_text_tail(path: Path, max_chars: int = 6000) -> str:
    # Si el archivo no existe, se devuelve una cadena vacía
    if not path.exists():
        return ""

    # Se lee el contenido del archivo como texto usando UTF-8
    text = path.read_text(encoding="utf-8", errors="replace")
    # Se devuelve solo el final del texto, limitando a max_chars caracteres
    return text[-max_chars:]



# Función para extraer la ruta de los resultados desde la salida estándar del proceso, buscando una línea que indique dónde se guardaron los resultados
def extract_result_path(stdout_text: str) -> str | None:
    # Se busca en la salida estándar una línea que siga el formato de finalización y se extrae la ruta de esa línea
    matches = re.findall(r"\[FIN\] Resultados guardados en:\s*(.+)", stdout_text)
    return matches[-1].strip() if matches else None # Si se encuentra una línea que indique dónde se guardaron los resultados, se devuelve la ruta extraída, de lo contrario se devuelve None



# Función principal
def main() -> None:
    os.chdir(UI_DIR) # Esto asegura que los archivos estáticos se sirvan correctamente desde el directorio del UI
    RUNS_DIR.mkdir(exist_ok=True) # Asegura que el directorio de ejecuciones exista para almacenar los resultados
    MPLCONFIG_DIR.mkdir(exist_ok=True) # Asegura que el directorio de configuración de Matplotlib exista para evitar problemas con gráficos en entornos sin GUI
    server = ThreadingHTTPServer(("127.0.0.1", 8081), BenchmarkRequestHandler) # Inicia el servidor en localhost:8081
    print("Serving YOLO Benchmark UI at http://127.0.0.1:8081") # Informa al usuario sobre la URL donde se puede acceder a la interfaz
    print(f"Using Python executable: {PYTHON_EXECUTABLE}") # Informa al usuario sobre el ejecutable de Python que se está utilizando para correr los benchmarks
    server.serve_forever() # Inicia el bucle de eventos del servidor para manejar las solicitudes entrantes


if __name__ == "__main__":
    main()
