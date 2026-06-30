const tabButtons = document.querySelectorAll(".tab"); //Botones de las pestañas
const tabPanels = document.querySelectorAll(".tab-panel"); // Paneles de las pestañas
const form = document.querySelector("#benchmarkForm"); // Formulario de benchmark
const resolutionForm = document.querySelector("#resolutionForm"); // Formulario de resolución
const transformForm = document.querySelector("#transformForm");
const summary = document.querySelector("#summary"); // Sección de resumen de benchmark
const summaryOutput = document.querySelector("#summaryOutput"); // Elemento para mostrar el resultado de benchmark
const resolutionSummary = document.querySelector("#resolutionSummary"); // Sección de resumen de resolución
const resolutionSummaryOutput = document.querySelector("#resolutionSummaryOutput"); // Elemento para mostrar el resultado de resolución
const transformSummary = document.querySelector("#transformSummary");
const transformSummaryOutput = document.querySelector("#transformSummaryOutput");
const completionModal = document.querySelector("#completionModal"); // Modal de finalización
const completionPath = document.querySelector("#completionPath"); // Elemento para mostrar la ruta del resultado en el modal de finalización
const closeCompletionModal = document.querySelector("#closeCompletionModal"); // Para cerrar el modal de finalización
const executionModal = document.querySelector("#executionModal"); // Modal de ejecución
const executionStatus = document.querySelector("#executionStatus"); // Elemento para mostrar el estado de la ejecución en el modal de ejecución
const executionJobMeta = document.querySelector("#executionJobMeta"); // Elemento para mostrar información adicional del trabajo en ejecución (ID, PID...) en el modal de ejecución
const cancelExecutionButton = document.querySelector("#cancelExecutionButton"); // Botón para cancelar la ejecución
const validModelExtensions = [".pt", ".onnx", ".torchscript", ".xml", ".engine"]; // Extensiones válidas para modelos personalizados
const validResolutionModelExtensions = [".pt", ".pth"]; // Extensiones válidas para modelos personalizados si no se permiten exportaciones
let activeJob = null;

// Comprueba que haya un modelo personalizado o, en su defecto, un modelo base junto con al menos un tamaño.
function hasValidModelSelection(models, modelSizes, customModels) {
  return customModels.length > 0 || (models.length > 0 && modelSizes.length > 0);
}


// Inicialización de los selectores personalizados para modelos, datasets y resoluciones
const benchmarkCustomModels = createCustomModelPicker({
  addButton: document.querySelector("#addModelButton"), // Botón para agregar modelos personalizados en el benchmark
  fileInput: document.querySelector("#customModelInput"), // Input de archivo para modelos personalizados en el benchmark
  list: document.querySelector("#customModelList"), // Lista para mostrar los modelos personalizados seleccionados en el benchmark
  hint: document.querySelector("#modelHint"), // Elemento para mostrar mensajes relacionados con los modelos personalizados en el benchmark
  validExtensions: validModelExtensions, //Extensiones válidas definidas arriba
  invalidMessage: "Invalid model file",
});

// Selector personalizado para modelos en la pestaña de resolution, con validaciones específicas para ese caso (igual pero para resolutions)
const resolutionCustomModels = createCustomModelPicker({
  addButton: document.querySelector("#resolutionAddModelButton"),
  fileInput: document.querySelector("#resolutionCustomModelInput"),
  list: document.querySelector("#resolutionCustomModelList"),
  hint: document.querySelector("#resolutionModelHint"),
  validExtensions: validResolutionModelExtensions,
  invalidMessage: "Invalid PyTorch model file",
});

// Selector personalizado para modelo(s) en la pestaña de transform, con validaciones específicas para ese caso (igual pero para transform)
const transformCustomModels = createCustomModelPicker({
  addButton: document.querySelector("#transformAddModelButton"), // Botón para agregar modelos personalizados en la pestaña de transform
  fileInput: document.querySelector("#transformCustomModelInput"), // Input de archivo para modelos personalizados en la pestaña de transform
  list: document.querySelector("#transformCustomModelList"), // Lista para mostrar los modelos personalizados seleccionados en la pestaña de transform
  hint: document.querySelector("#transformModelHint"), // Elemento para mostrar mensajes relacionados con los modelos personalizados en la pestaña de transform
  validExtensions: validModelExtensions, // Extensiones válidas definidas arriba
  invalidMessage: "Invalid model file", // Mensaje de error para archivos de modelo no válidos en la pestaña de transform
  single: true, // Permite seleccionar solo un modelo personalizado en la pestaña de transform
  onChange: syncTransformSelectionState, // Función para sincronizar el estado de selección de modelos en la pestaña de transform, que se llama cada vez que se agrega o elimina un modelo personalizado
});

// Selector personalizado para dataset en el benchmark, con validaciones específicas para archivos de dataset
const benchmarkCustomDataset = createCustomDatasetPicker({
  addButton: document.querySelector("#addDatasetButton"), // Botón para agregar un dataset personalizado en el benchmark
  fileInput: document.querySelector("#customDatasetInput"), // Input de archivo para dataset personalizado en el benchmark
  list: document.querySelector("#customDatasetList"), // Lista para mostrar el dataset personalizado seleccionado en el benchmark
  hint: document.querySelector("#datasetHint"), // Elemento para mostrar mensajes relacionados con el dataset personalizado en el benchmark
  downloadCoco: form.elements.namedItem("downloadCoco"), // Checkbox para descargar COCO en el benchmark, que se deshabilita si se selecciona un dataset personalizado
  subsetSize: form.elements.namedItem("subsetSize"), // Input para el tamaño del subconjunto en el benchmark, que se deshabilita si se selecciona un dataset personalizado
  copyImages: form.elements.namedItem("copyImages"), // Checkbox para copiar imágenes en el benchmark, que se deshabilita si se selecciona un dataset personalizado
  overwriteSubset: form.elements.namedItem("overwriteSubset"), // Checkbox para sobrescribir el subconjunto en el benchmark, que se deshabilita si se selecciona un dataset personalizado
});

// Selector personalizado para dataset en la pestaña de resolución, con validaciones específicas para archivos de dataset (igual pero para resolutions)
const resolutionCustomDataset = createCustomDatasetPicker({
  addButton: document.querySelector("#resolutionAddDatasetButton"), // Botón para agregar un dataset personalizado en la pestaña de resolución
  fileInput: document.querySelector("#resolutionCustomDatasetInput"), // Input de archivo para dataset personalizado en la pestaña de resolución
  list: document.querySelector("#resolutionCustomDatasetList"), // Lista para mostrar el dataset personalizado seleccionado en la pestaña de resolución
  hint: document.querySelector("#resolutionDatasetHint"), // Elemento para mostrar mensajes relacionados con el dataset personalizado en la pestaña de resolución
  downloadCoco: resolutionForm.elements.namedItem("resolutionDownloadCoco"), // Checkbox para descargar COCO en la pestaña de resolución, que se deshabilita si se selecciona un dataset personalizado
  subsetSize: resolutionForm.elements.namedItem("resolutionSubsetSize"), // Input para el tamaño del subconjunto en la pestaña de resolución, que se deshabilita si se selecciona un dataset personalizado
  copyImages: resolutionForm.elements.namedItem("resolutionCopyImages"), // Checkbox para copiar imágenes en la pestaña de resolución, que se deshabilita si se selecciona un dataset personalizado
  overwriteSubset: resolutionForm.elements.namedItem("resolutionOverwriteSubset"), // Checkbox para sobrescribir el subconjunto en la pestaña de resolución, que se deshabilita si se selecciona un dataset personalizado
});

// Selector personalizado para dataset en la pestaña de transform, con validaciones específicas para archivos de dataset (igual pero para transform)
const transformCustomDataset = createCustomDatasetPicker({
  addButton: document.querySelector("#transformAddDatasetButton"), // Botón para agregar un dataset personalizado en la pestaña de transform
  fileInput: document.querySelector("#transformCustomDatasetInput"), // Input de archivo para dataset personalizado en la pestaña de transform
  list: document.querySelector("#transformCustomDatasetList"), // Lista para mostrar el dataset personalizado seleccionado en la pestaña de transform
  hint: document.querySelector("#transformDatasetHint"), // Elemento para mostrar mensajes relacionados con el dataset personalizado en la pestaña de transform
  downloadCoco: transformForm.elements.namedItem("transformDownloadCoco"), // Checkbox para descargar COCO en la pestaña de transform, que se deshabilita si se selecciona un dataset personalizado
  subsetSize: transformForm.elements.namedItem("transformSubsetSize"), // Input para el tamaño del subconjunto en la pestaña de transform, que se deshabilita si se selecciona un dataset personalizado
  copyImages: transformForm.elements.namedItem("transformCopyImages"), // Checkbox para copiar imágenes en la pestaña de transform, que se deshabilita si se selecciona un dataset personalizado
  overwriteSubset: transformForm.elements.namedItem("transformOverwriteSubset"), // Checkbox para sobrescribir el subconjunto en la pestaña de transform, que se deshabilita si se selecciona un dataset personalizado
});

// Selector personalizado para resoluciones, con validaciones específicas para formatos de resolución (como "640", "640x640" o "1280x720")
const manualResolutions = createResolutionPicker({
  addButton: document.querySelector("#addResolutionButton"), // Botón para agregar una resolución personalizada en la pestaña de resolución
  inputWrap: document.querySelector("#resolutionInputWrap"), // Contenedor del input para agregar resoluciones, que se muestra u oculta según se necesite
  input: document.querySelector("#resolutionInput"), // Input para ingresar una resolución personalizada en la pestaña de resolución
  saveButton: document.querySelector("#saveResolutionButton"), // Botón para guardar la resolución ingresada en el input de la pestaña de resolución
  cancelButton: document.querySelector("#cancelResolutionButton"), // Botón para cancelar la acción de agregar una resolución personalizada en la pestaña de resolución
  list: document.querySelector("#resolutionList"), // Lista para mostrar las resoluciones personalizadas agregadas en la pestaña de resolución
  hint: document.querySelector("#resolutionHint"), // Elemento para mostrar mensajes relacionados con las resoluciones personalizadas en la pestaña de resolución
});

// Selector personalizado para cargar un archivo de resoluciones
const resolutionFile = createResolutionFilePicker({
  addButton: document.querySelector("#addResolutionFileButton"), // Botón para cargar un archivo de resoluciones en la pestaña de resolución
  fileInput: document.querySelector("#resolutionFileInput"), // Input de archivo para cargar un archivo de resoluciones en la pestaña de resolución
  list: document.querySelector("#resolutionFileList"), // Lista para mostrar todos los archivos de resoluciones cargados
  hint: document.querySelector("#resolutionFileHint"), // Elemento para mostrar mensajes relacionados con el archivo de resoluciones en la pestaña de resolución
  resolutions: manualResolutions, // Referencia al selector de resoluciones manuales para agregar las resoluciones del archivo cargado
});

// Manejo de eventos para la navegación entre pestañas
tabButtons.forEach((button) => {
  // Al hacer clic en un botón de pestaña, se activa esa pestaña y se muestra su panel correspondiente, ocultando los demás
  button.addEventListener("click", () => {
    const target = button.dataset.tab;

    // Actualizar el estado de los botones de las pestañas para reflejar cuál está activa
    tabButtons.forEach((tab) => {
      tab.classList.toggle("is-active", tab === button);
      tab.setAttribute("aria-selected", String(tab === button));
    });

    // Actualizar la visibilidad de los paneles de las pestañas para mostrar solo el panel correspondiente a la pestaña activa
    tabPanels.forEach((panel) => {
      panel.classList.toggle("is-active", panel.id === target);
    });
  });
});

// Manejo de eventos para el formulario de benchmark
closeCompletionModal.addEventListener("click", () => {
  completionModal.hidden = true; // Al hacer clic en el botón de cerrar el modal de finalización, se oculta el modal
});

wireTransformModelExclusivity(); // Función para manejar la exclusividad de selección de modelos en la pestaña de transform, asegurando que solo se pueda seleccionar un modelo a la vez
enableToggleableRadioGroup('input[name="transformModel"], input[name="transformModelSize"], input[name="transformExtension"], input[name="transformPrecision"]'); // Función para habilitar la exclusividad de selección en grupos de botones de radio en la pestaña de transform, permitiendo que solo se pueda seleccionar un botón a la vez dentro de cada grupo

// Manejo de eventos para el botón de cancelar ejecución, que solicita al servidor la cancelación del trabajo en ejecución
cancelExecutionButton.addEventListener("click", async () => {
  // Si no hay un trabajo activo o si ya se está cancelando, no hacer nada
  if (!activeJob || activeJob.cancelling) {
    return;
  }

  // Marcar el trabajo como en proceso de cancelación, deshabilitar el botón de cancelar y actualizar el estado en el modal de ejecución
  activeJob.cancelling = true;
  cancelExecutionButton.disabled = true;
  executionStatus.textContent = "Solicitando cancelación...";

  try {
    // Enviar una solicitud al servidor para cancelar el trabajo en ejecución utilizando su ID
    const response = await fetch(`/api/jobs/${activeJob.id}/cancel`, {
      method: "POST",
    });
    // Esperar la respuesta del servidor y parsearla como JSON para obtener el resultado de la solicitud de cancelación
    const result = await response.json();
    // Actualizar el estado en el modal de ejecución con el mensaje proporcionado por el servidor o el mensaje por defecto:
    executionStatus.textContent = result.message || "Cancelación solicitada. Esperando a que el proceso termine.";
  // Si pasa algún error al cancelar la solicitud:
  } catch (error) {
    activeJob.cancelling = false; // Se marca el trabajo como qu eno se cancela
    cancelExecutionButton.disabled = false; // Se habilita el botón de cancelar nuevamente
    executionStatus.textContent = "No se pudo solicitar la cancelación."; // Se imprime mensaje de error
  }
});

// Manejo de eventos para el formulario de benchmark, para limpiar los datos y ocultar el resumen al resetear el formulario
form.addEventListener("reset", () => {
  window.setTimeout(() => {
    benchmarkCustomModels.clear(); // Limpiar los modelos personalizados seleccionados en el benchmark
    benchmarkCustomDataset.clear(); // Limpiar el dataset personalizado seleccionado en el benchmark
    summary.hidden = true; // Ocultar la sección de resumen del benchmark
  }, 0);
});

// Manejo de eventos para el formulario de benchmark, para recopilar la configuración ingresada por el usuario, enviar la solicitud al servidor y mostrar el resumen al finalizar
form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const data = new FormData(form); // Recopilar los datos del formulario para construir la configuración del benchmark
  const configuration = { // Construir la configuración del benchmark a partir de los datos del formulario
    models: data.getAll("models"),
    modelSizes: data.getAll("modelSizes"),
    customModels: benchmarkCustomModels.values(),
    customDataset: benchmarkCustomDataset.value(),
    extensions: data.getAll("extensions"),
    precision: data.get("precision"),
    parameters: {
      imgsz: data.get("imgsz"),
      batch: data.get("batch"),
      projectDir: data.get("projectDir"),
      runName: data.get("runName"),
      exportOutputDir: data.get("exportOutputDir"),
      subsetSize: data.get("subsetSize"),
      jetsonMode: data.get("jetsonMode"),
      jetsonClocks: data.get("jetsonClocks"),
      warmup: data.get("warmup"),
      savePredictions: data.has("savePredictions"),
      predictionSaveEvery: data.get("predictionSaveEvery"),
      copyImages: data.has("copyImages"),
      downloadCoco: data.has("downloadCoco"),
      overwriteSubset: data.has("overwriteSubset"),
      device: data.get("device"),
    },
  };

  // Aviso si el usuario no selecciona al menos un modelo
  if (!hasValidModelSelection(configuration.models, configuration.modelSizes, configuration.customModels)) {
    window.alert("Select at least one custom model, or select at least one base model combined with a model size.");
    return;
  }

  // Enviar la configuración al servidor para ejecutar el benchmark y mostrar el resumen al finalizar
  await runBenchmark(configuration); // Ejecutar el benchmark con la configuración recopilada, await para esperar a que se complete antes de mostrar el resumen
  summary.hidden = false; // Mostrar la sección de resumen del benchmark al finalizar la ejecución
  summary.scrollIntoView({ behavior: "smooth", block: "nearest" }); // Desplazarse suavemente hacia la sección de resumen del benchmark
});


// Evento para limpiar los datos ingresados y ocultar el resumen al resetear el formulario de resolución
resolutionForm.addEventListener("reset", () => { // Al resetear el formulario de resolución, se limpian los datos ingresados y se oculta el resumen de resolución
  window.setTimeout(() => {
    manualResolutions.clear(); // Limpiar las resoluciones personalizadas agregadas manualmente en la pestaña de resolución
    resolutionFile.clear(); // Limpiar el archivo de resoluciones cargado en la pestaña de resolución
    resolutionCustomModels.clear(); // Limpiar los modelos personalizados seleccionados en la pestaña de resolución
    resolutionCustomDataset.clear(); // Limpiar el dataset personalizado seleccionado en la pestaña de resolución
    resolutionSummary.hidden = true; // Ocultar la sección de resumen de resolución
  }, 0);
});

// Evento para limpiar los datos ingresados y ocultar el resumen al resetear el formulario de transform
transformForm.addEventListener("reset", () => {
  window.setTimeout(() => {
    transformCustomModels.clear(); // Limpiar los modelos personalizados seleccionados en la pestaña de transform
    transformCustomDataset.clear(); // Limpiar el dataset personalizado seleccionado en la pestaña de transform
    transformSummary.hidden = true; // Ocultar la sección de resumen de transform
    syncTransformSelectionState(); // Sincronizar el estado de selección de modelos en la pestaña de transform para reflejar los cambios realizados al resetear el formulario
  }, 0);
});

// Función para enviar la configuración de resolución al servidor
resolutionForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  const data = new FormData(resolutionForm); // Recopilar los datos del formulario de resolución para construir la configuración de resolución
  const configuration = { // Construir la configuración de resolución a partir de los datos del formulario
    resolutionFile: resolutionFile.value(),
    resolutions: manualResolutions.values(),
    models: data.getAll("resolutionModels"),
    modelSizes: data.getAll("resolutionModelSizes"),
    customModels: resolutionCustomModels.values(),
    customDataset: resolutionCustomDataset.value(),
    parameters: {
      projectDir: data.get("resolutionProjectDir"),
      runName: data.get("resolutionRunName"),
      subsetSize: data.get("resolutionSubsetSize"),
      device: data.get("resolutionDevice"),
      savePredictions: data.has("resolutionSavePredictions"),
      predictionSaveEvery: data.get("resolutionPredictionSaveEvery"),
      downloadCoco: data.has("resolutionDownloadCoco"),
      copyImages: data.has("resolutionCopyImages"),
      overwriteSubset: data.has("resolutionOverwriteSubset"),
      jetsonMode: data.get("resolutionJetsonMode"),
      jetsonClocks: data.get("resolutionJetsonClocks"),
    },
  };

  // Aviso si el usuario no selecciona al menos un modelo
  if (!hasValidModelSelection(configuration.models, configuration.modelSizes, configuration.customModels)) {
    window.alert("Select at least one custom model, or select both a base model and a model size.");
    return;
  }

  // Aviso si el usuario no selecciona al menos una resolución
  if (configuration.resolutions.length === 0) {
    window.alert("Select at least one resolution before running the resolution benchmark.");
    return;
  }

  await runResolutionBenchmark(configuration); // Ejecutar el benchmark de resolución con la configuración recopilada, await para esperar a que se complete antes de mostrar el resumen
  resolutionSummary.hidden = false; // Mostrar la sección de resumen de resolución al finalizar la ejecución
  resolutionSummary.scrollIntoView({ behavior: "smooth", block: "nearest" }); // Desplazarse suavemente hacia la sección de resumen de resolución
});

// Función para enviar la configuración de transform al servidor
transformForm.addEventListener("submit", async (event) => {
  event.preventDefault();

  const data = new FormData(transformForm); // Se recopilan los datos del formulario de transform para construir la configuración de transform
  const baseModel = data.get("transformModel"); // Se obtiene el modelo base seleccionado en el formulario de transform
  const modelSize = data.get("transformModelSize"); // Se obtiene el tamaño del modelo seleccionado en el formulario de transform
  const customModels = transformCustomModels.values(); // Se obtienen los modelos personalizados seleccionados en el formulario de transform
  const useCustomModel = customModels.length > 0; // Se determina si se está utilizando un modelo personalizado en el formulario de transform

  // Si no se selecciona un modelo base y un tamaño de modelo, o si no se agrega un modelo personalizado
  if (!useCustomModel && (!baseModel || !modelSize)) {
    window.alert("Select one base model and one model size, or add one custom model."); // Se muestra un mensaje de alerta si no se cumple la condición anterior
    return;
  }

  // Si se usa customModel pero se selecciona más de un modelo personalizado, se muestra un mensaje de alerta indicando que solo se puede seleccionar uno
  if (useCustomModel && customModels.length !== 1) {
    window.alert("Select exactly one custom model for Transform.");
    return;
  }

  // Se construye la configuración de transform a partir de los datos del formulario
  const configuration = {
    model: baseModel,
    modelSize,
    extension: data.get("transformExtension"),
    customModels,
    customDataset: transformCustomDataset.value(),
    precision: data.get("transformPrecision"),
    parameters: {
      imgsz: data.get("transformImgsz"),
      batch: data.get("transformBatch"),
      warmup: data.get("transformWarmup"),
      projectDir: data.get("transformProjectDir"),
      runName: data.get("transformRunName"),
      exportOutputDir: data.get("transformExportOutputDir"),
      subsetSize: data.get("transformSubsetSize"),
      jetsonMode: data.get("transformJetsonMode"),
      jetsonClocks: data.get("transformJetsonClocks"),
      savePredictions: data.has("transformSavePredictions"),
      predictionSaveEvery: data.get("transformPredictionSaveEvery"),
      copyImages: data.has("transformCopyImages"),
      downloadCoco: data.has("transformDownloadCoco"),
      overwriteSubset: data.has("transformOverwriteSubset"),
      device: data.get("transformDevice"),
      enableRotate: data.has("transformEnableRotate"),
      rotateDegrees: data.get("transformRotateDegrees"),
      colorTransform: data.get("transformColorTransform"),
    },
  };

  // Si no se selecciona ninguna transformación (rotación o transformación de color), se muestra un mensaje de alerta indicando que se debe seleccionar al menos una
  if (!configuration.parameters.enableRotate && configuration.parameters.colorTransform === "none") {
    window.alert("Select at least one transformation in addition to the Original baseline.");
    return;
  }

  // Se envía la configuración de transform al servidor para ejecutar el benchmark de transform y mostrar el resumen al finalizar
  await runTransformBenchmark(configuration);
  transformSummary.hidden = false;
  transformSummary.scrollIntoView({ behavior: "smooth", block: "nearest" });
});


async function runBenchmark(configuration) { // Para enviar la configuración de benchmark al servidor
  const payload = new FormData(); // Crear un FormData para enviar la configuración y los archivos al servidor
  payload.append("config", JSON.stringify(configuration)); // Agregar la configuración del benchmark como un campo JSON en el FormData
  benchmarkCustomModels.files().forEach((file) => payload.append("customModels", file)); // Agregar los archivos de modelos personalizados seleccionados al FormData
  const datasetFile = benchmarkCustomDataset.file(); // Obtener el archivo del dataset personalizado seleccionado, si existe
  if (datasetFile) { // Si hay un dataset personalizado seleccionado, agregarlo al FormData
    payload.append("customDataset", datasetFile);
  }
  // Enviar la configuración y los archivos al servidor para ejecutar el benchmark y mostrar el resumen al finalizar
  await postRunRequest("/api/run/benchmark", payload, summaryOutput, configuration);
}


//Lo mismo pero para resolución, se envía la configuración de resolución y los archivos relacionados al servidor para ejecutar el benchmark de resolución y mostrar el resumen al finalizar
async function runResolutionBenchmark(configuration) {
  const payload = new FormData();
  payload.append("config", JSON.stringify(configuration));
  resolutionCustomModels.files().forEach((file) => payload.append("customModels", file));
  const datasetFile = resolutionCustomDataset.file();
  if (datasetFile) {
    payload.append("customDataset", datasetFile);
  }
  //Enviar la configuración de resolución y los archivos relacionados al servidor para ejecutar el benchmark de resolución y mostrar el resumen al finalizar
  await postRunRequest("/api/run/resolution", payload, resolutionSummaryOutput, configuration);
}

// Lo mismo pero para transform, se envía la configuración de transform y los archivos relacionados al servidor para ejecutar el benchmark de transform y mostrar el resumen al finalizar
async function runTransformBenchmark(configuration) {
  const payload = new FormData(); // Crear un FormData para enviar la configuración y los archivos al servidor
  payload.append("config", JSON.stringify(configuration)); // Agregar la configuración del benchmark de transform como un campo JSON en el FormData
  transformCustomModels.files().forEach((file) => payload.append("customModels", file)); // Agregar los archivos de modelos personalizados seleccionados al FormData
  const datasetFile = transformCustomDataset.file(); // Obtener el archivo del dataset personalizado seleccionado, si existe
  // Si hay un dataset personalizado seleccionado, agregarlo al FormData
  if (datasetFile) {
    payload.append("customDataset", datasetFile);
  }
  // Enviar la configuración y los archivos al servidor para ejecutar el benchmark de transform y mostrar el resumen al finalizar
  await postRunRequest("/api/run/transform", payload, transformSummaryOutput, configuration);
}

// Función genérica para enviar una solicitud de ejecución al servidor, manejar la respuesta y actualizar el resumen correspondiente, utilizada tanto para benchmark como para resolución
async function postRunRequest(endpoint, payload, output, configuration) {
  if (activeJob) {
    window.alert("There is already a running execution. Cancel it or wait for it to finish.");
    return;
  }

  output.textContent = "Starting benchmark...";
  showExecutionModal("Preparando ejecución...");
  setFormSubmissionState(true);

  try {
    // Enviar la solicitud al servidor para ejecutar el script adecuado con la configuración y archivos proporcionados, y esperar la respuesta
    const response = await fetch(endpoint, {
      method: "POST",
      body: payload,
    });
    const result = await response.json(); // Parsear la respuesta del servidor como JSON para obtener el resultado de la ejecución

    // Actualizar el resumen con la configuración enviada y el resultado inicial de la ejecución, que puede incluir información como si la solicitud fue aceptada, el ID del trabajo, etc.
    output.textContent = JSON.stringify(
      {
        configuration,
        execution: result,
      },
      null,
      2,
    );
    // Si la solicitud fue aceptada y se proporcionó un ID de trabajo
    if (result.ok && result.jobId) {
      activeJob = {
        id: result.jobId,
        output,
      };
      updateExecutionModal({
        message: "El programa se está ejecutando.",
        jobId: result.jobId,
        pid: result.pid,
      });
      // Iniciar un proceso de polling para consultar el estado del trabajo periódicamente hasta que se complete, y actualizar el resumen con los resultados finales
      await pollJobUntilFinished(result.jobId, output, configuration);
    }
    // Si la solicitud no fue aceptada, actualizar el resumen con el error proporcionado por el servidor
  } catch (error) {
    output.textContent = JSON.stringify(
      {
        configuration,
        execution: {
          ok: false,
          error:
            "Could not contact the local server. Start it with: python3 server.py from TFG/yolo-benchmark-ui.",
          detail: String(error),
        },
      },
      null,
      2,
    );
    hideExecutionModal();
  } finally {
    if (!activeJob) {
      setFormSubmissionState(false);
    }
  }
}



// Función para realizar polling al servidor para consultar el estado de un trabajo en ejecución, actualizando el resumen con la información obtenida en cada consulta, y mostrando un popup de finalización cuando el trabajo se complete
async function pollJobUntilFinished(jobId, output, configuration) {
  const pollIntervalMs = 2500;
  // Realizar consultas periódicas al servidor para obtener el estado del trabajo hasta que se complete o falle, actualizando el resumen con la información obtenida en cada consulta
  while (true) {
    await wait(pollIntervalMs);

    // Consultar el estado del trabajo al servidor utilizando el ID del trabajo proporcionado, y esperar la respuesta
    try {
      const response = await fetch(`/api/jobs/${jobId}`); // Realizar una solicitud GET al servidor para obtener el estado del trabajo utilizando su ID
      const status = await response.json(); // Parsear la respuesta del servidor como JSON para obtener el estado actual del trabajo, que puede incluir información como si el trabajo está en ejecución, si ha finalizado, si ha fallado, la ruta del resultado, etc.
      // Actualizar el resumen con la configuración enviada y el estado actual de la ejecución obtenido del servidor
      output.textContent = JSON.stringify(
        {
          configuration,
          execution: status,
        },
        null,
        2,
      );
      updateExecutionModal({
        message: buildExecutionMessage(status),
        jobId,
        pid: status.pid,
      });

      // Si el trabajo ha finalizado exitosamente, mostrar un popup de finalización con la ruta del resultado, y salir del loop de polling
      if (status.status === "finished") {
        clearActiveJob();
        showCompletionPopup(status.resultPath || "ruta no detectada");
        return;
      }
      // Si el trabajo ha sido cancelado, salir del loop de polling (el resumen ya se actualizó con el estado de cancelación)
      if (status.status === "cancelled") {
        clearActiveJob();
        return;
      }
      // Si el trabajo ha fallado, salir del loop de polling (el resumen ya se actualizó con el estado de fallo)
      if (status.status === "failed") {
        clearActiveJob();
        return;
      }
    } catch (error) {
      // Si ocurre un error al consultar el estado del trabajo, actualizar el resumen con la configuración enviada y el error ocurrido, y salir del loop de polling
      output.textContent = JSON.stringify(
        {
          configuration,
          execution: {
            ok: false,
            error: "Could not poll job status.",
            detail: String(error),
          },
        },
        null,
        2,
      );
      // Salir del loop de polling en caso de error, ya que no se puede continuar consultando el estado del trabajo
      clearActiveJob();
      return;
    }
  }
}


// Función para mostrar un popup de finalización con la ruta del resultado cuando un trabajo ha finalizado exitosamente
function showCompletionPopup(path) {
  completionPath.textContent = path;
  completionModal.hidden = false; // Se marca el modal de finalización como visible
}

// Función para mostrar el modal de ejecución
function showExecutionModal(message) {
  executionStatus.textContent = message; // Se establece el mensaje de estado en el modal de ejecución
  executionJobMeta.textContent = ""; // Se limpia la información de metadatos del trabajo en el modal de ejecución
  cancelExecutionButton.disabled = false; // Se habilita el botón de cancelar ejecución en el modal de ejecución
  executionModal.hidden = false; // Se marca el modal como visible
}

// Función para ocultar el modal de ejecución
function hideExecutionModal() {
  executionModal.hidden = true; // Se marca el modal como oculto
}

// Función para actualizar el modal de ejecución con un mensaje y metadatos del trabajo (ID y PID)
function updateExecutionModal({ message, jobId, pid }) {
  executionStatus.textContent = message; // Se establece el mensaje de estado en el modal de ejecución
  executionJobMeta.textContent = `Job ${jobId}${pid ? ` · PID ${pid}` : ""}`; // Se establece la información de metadatos del trabajo en el modal de ejecución, mostrando el ID del trabajo y el PID si está disponible
}

// Función para limpiar el estado del trabajo activo, ocultar el modal de ejecución y habilitar los botones de envío del formulario
function clearActiveJob() {
  activeJob = null; // Se limpia la referencia al trabajo activo, indicando que no hay un trabajo en ejecución
  hideExecutionModal(); // Se oculta el modal de ejecución, ya que el trabajo ha finalizado o ha sido cancelado
  setFormSubmissionState(false); // Se habilitan los botones de envío del formulario, permitiendo al usuario enviar nuevas solicitudes de ejecución
}

// Función para habilitar o deshabilitar los botones de envío del formulario según el estado de ejecución (si hay un trabajo en ejecución o no)
function setFormSubmissionState(isRunning) {
  const submitButtons = document.querySelectorAll('button[type="submit"]'); // Se seleccionan todos los botones de envío del formulario en la página
  submitButtons.forEach((button) => {
    button.disabled = isRunning; // Se habilitan o deshabilitan los botones de envío según el estado de ejecución, evitando que el usuario envíe nuevas solicitudes mientras hay un trabajo en ejecución
  });
}

// Función para construir un mensaje de estado de ejecución basado en el estado del trabajo obtenido del servidor, que se muestra en el modal de ejecución
function buildExecutionMessage(status) {
  // Si el estado del trabajo es "cancelling":
  if (status.status === "cancelling") {
    return "Cancelación solicitada. Esperando a que el proceso termine.";
  }

  // Si el estado del trabajo es "cancelled":
  if (status.status === "cancelled") {
    return "La ejecución se ha cancelado.";
  }

  // Si el estado del trabajo es "finished":
  if (status.status === "finished") {
    return "La ejecución ha finalizado correctamente.";
  }

  // Si el estado del trabajo es "failed":
  if (status.status === "failed") {
    return "La ejecución ha terminado con error.";
  }

  // Si el estado del trabajo es "running" o cualquier otro estado, se muestra un mensaje indicando que el programa se está ejecutando
  return "El programa se está ejecutando.";
}



// Función auxiliar para esperar un número específico de milisegundos, utilizada para implementar el polling con intervalos entre consultas
function wait(milliseconds) {
  return new Promise((resolve) => {
    window.setTimeout(resolve, milliseconds);
  });
}



// Función para crear un selector personalizado de resoluciones
function createResolutionPicker({ addButton, inputWrap, input, saveButton, cancelButton, list, hint }) {

  // Utilizamos un Set para almacenar las resoluciones seleccionadas (no duplicados)
  const selectedResolutions = new Set();

  // Botón para mostrar el input de agregar resolución personalizada
  addButton.addEventListener("click", () => {
    showInput();
  });

  // Botón para guardar la resolución ingresada en el input
  saveButton.addEventListener("click", () => {
    add(input.value);
  });

  // Botón para cancelar la acción de agregar una resolución personalizada, ocultando el input y limpiando cualquier mensaje de error
  cancelButton.addEventListener("click", () => {
    hideInput();
    hint.textContent = "";
  });

  // Manejo de eventos para el input de resolución personalizada, para permitir guardar la resolución con Enter o cancelar con Escape
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      add(input.value);
    }

    // Si se presiona Escape, se oculta el input y se limpia cualquier mensaje de error en el hint
    if (event.key === "Escape") {
      hideInput();
      hint.textContent = "";
    }
  });

  // Función para agregar una resolución a la lista de resoluciones seleccionadas, validando el formato de la resolución ingresada y mostrando mensajes de error si es necesario
  function add(value) {
    // Validar y normalizar la resolución ingresada, permitiendo formatos como "640", "640x640" o "1280 x 720"
    const normalized = normalizeResolution(value);
    // Si la resolución no es válida, mostrar un mensaje de error en el hint y no agregarla a la lista
    if (!normalized) {
      hint.textContent = "Use a valid resolution like 640, 640x640 or 1280 x 720.";
      return false;
    }

    // Si la resolución es válida, agregarla al Set de resoluciones seleccionadas
    selectedResolutions.add(normalized);
    // Renderizar la lista de resoluciones seleccionadas para mostrar la nueva resolución agregada
    render();
    // Ocultar el input de agregar resolución personalizada y limpiar cualquier mensaje de error en el hint
    hideInput();
    hint.textContent = "";
    return true;
  }

  // Función para agregar múltiples resoluciones a la lista de resoluciones seleccionadas, utilizada para agregar las resoluciones de un archivo cargado, validando cada resolución y mostrando mensajes de error para las que no sean válidas
  function addMany(values) {
    const rejected = [];

    // Para cada valor de resolución proporcionado, validar y normalizar el formato
    values.forEach((value) => {
      // Validar y normalizar la resolución, permitiendo formatos como "640", "640x640" o "1280 x 720"
      const normalized = normalizeResolution(value);
      // Si la resolución es válida, agregarla al Set de resoluciones seleccionadas
      if (normalized) {
        selectedResolutions.add(normalized);
        // Si la resolución no es válida pero no está vacía, agregarla a la lista de rechazadas para mostrar un mensaje de error
      } else if (value.trim()) {
        rejected.push(value.trim());
      }
    });

    // Renderizar la lista de resoluciones seleccionadas para mostrar las nuevas resoluciones agregadas
    render();
    return rejected;
  }

  // Función para mostrar el input de agregar resolución personalizada
  function showInput() {
    inputWrap.hidden = false; // Mostrar el contenedor del input para agregar resolución personalizada
    addButton.hidden = true; // Ocultar el botón de agregar resolución personalizada mientras se muestra el input
    input.value = ""; // Limpiar el valor del input para agregar resolución personalizada
    input.focus();
  }

  // Función para ocultar el input de agregar resolución personalizada
  function hideInput() {
    inputWrap.hidden = true; // Ocultar el contenedor del input para agregar resolución personalizada
    addButton.hidden = false; // Mostrar el botón de agregar resolución personalizada para permitir agregar otra resolución si se desea
    input.value = ""; // Limpiar el valor del input para agregar resolución personalizada
  }

  // Función para renderizar la lista de resoluciones seleccionadas
  function render() {
    list.replaceChildren(); // Limpiar la lista de resoluciones antes de renderizar las resoluciones seleccionadas

    // Para cada resolución seleccionada, crear un elemento de lista con un botón para eliminarla de la lista
    selectedResolutions.forEach((resolution) => {
      // Crear un elemento de lista para la resolución seleccionada
      const item = document.createElement("li");
      item.className = "model-chip";

      // Crear un span para mostrar la resolución seleccionada
      const label = document.createElement("span");
      label.textContent = resolution;

      // Crear un botón para eliminar la resolución seleccionada de la lista
      const removeButton = document.createElement("button");
      removeButton.className = "remove-model";
      removeButton.type = "button"; // Se establece el tipo de botón como button
      removeButton.setAttribute("aria-label", `Remove ${resolution}`);
      removeButton.textContent = "x";
      // Manejo de eventos para el botón de eliminar resolución, que elimina la resolución seleccionada del Set y vuelve a renderizar la lista
      removeButton.addEventListener("click", () => {
        selectedResolutions.delete(resolution);
        render();
      });

      item.append(label, removeButton); // Agregar el span y el botón al elemento de lista
      list.append(item); // Agregar el elemento de lista a la lista de resoluciones seleccionadas
    });
  }
  // Retornar un objeto con los métodos
  return {
    add,
    addMany,
    clear() {
      selectedResolutions.clear();
      hint.textContent = "";
      hideInput();
      render();
    },
    values() {
      return Array.from(selectedResolutions);
    },
  };
}



// Función para crear un selector personalizado de resoluciones a partir de un archivo (abre el sistema de ficheros)
function createResolutionFilePicker({ addButton, fileInput, list, hint, resolutions }) {
  const selectedFiles = new Map();

  function render() {
    list.innerHTML = "";

    selectedFiles.forEach((file) => {
      const item = document.createElement("li");
      item.className = "model-chip";
      item.title = file.name;

      const name = document.createElement("span");
      name.textContent = file.name;
      item.append(name);
      list.append(item);
    });
  }

  // Botón para mostrar el diálogo de selección de archivo para cargar un archivo de resoluciones
  addButton.addEventListener("click", () => {
    fileInput.click();
  });

  // Manejo de eventos para el input de archivo
  fileInput.addEventListener("change", () => {
    const files = Array.from(fileInput.files);

    // Si no se seleccionó ningún archivo, no hacer nada
    if (!files.length) return;

    const messages = [];

    files.forEach((file) => {
      // Validar que el archivo seleccionado tenga una extensión .txt.
      if (!file.name.toLowerCase().endsWith(".txt")) {
        messages.push(`Invalid file: ${file.name}`);
        return;
      }

      // El nombre identifica al fichero para evitar etiquetas duplicadas.
      if (selectedFiles.has(file.name)) {
        messages.push(`Already added: ${file.name}`);
        return;
      }

      // Se reserva el nombre antes de leer para evitar duplicados en una misma selección.
      selectedFiles.set(file.name, {
        name: file.name,
        size: file.size,
        importedCount: 0,
      });
      render();

      // Leemos el contenido del archivo seleccionado utilizando FileReader.
      const reader = new FileReader();
      reader.addEventListener("load", () => {
        const lines = String(reader.result || "")
          .split(/\r?\n/)
          .map((line) => line.trim())
          .filter(Boolean);
        const rejected = resolutions.addMany(lines);

        selectedFiles.set(file.name, {
          name: file.name,
          size: file.size,
          importedCount: lines.length - rejected.length,
        });

        if (rejected.length) {
          messages.push(
            `Ignored invalid resolution${rejected.length > 1 ? "s" : ""} in ${file.name}: ${rejected.join(", ")}`
          );
          hint.textContent = messages.join(" ");
        }
      });
      reader.addEventListener("error", () => {
        selectedFiles.delete(file.name);
        render();
        messages.push(`Could not read: ${file.name}`);
        hint.textContent = messages.join(" ");
      });
      reader.readAsText(file);
    });

    hint.textContent = messages.join(" ");
    fileInput.value = "";
  });

  // Devolver un objeto con métodos para limpiar la selección y obtener los archivos seleccionados
  return {
    clear() {
      selectedFiles.clear();
      render();
      hint.textContent = "";
      fileInput.value = "";
    },
    value() {
      return Array.from(selectedFiles.values());
    },
  };
}


// Función para crear un selector personalizado de modelos (abre el sistema de ficheros)
function createCustomModelPicker({ addButton, fileInput, list, hint, validExtensions, invalidMessage, single = false, onChange = null }) {
  const selectedModels = new Map();
  const selectedFiles = new Map();

  // Botón para mostrar el diálogo de selección de archivo para agregar modelos personalizados
  addButton.addEventListener("click", () => {
    fileInput.click();
  });

  // Manejo de eventos para el input de archivo, para agregar los modelos personalizados seleccionados a la lista de modelos seleccionados
  fileInput.addEventListener("change", () => {
    const files = Array.from(fileInput.files);
    const rejected = [];

    // Para cada archivo seleccionado:
    files.forEach((file) => {
      // Validar que el archivo tenga una extensión válida para modelos personalizados
      if (!isValidModel(file.name, validExtensions)) {
        rejected.push(file.name); // Si el archivo no es válido, agregar su nombre a la lista de rechazados para mostrar un mensaje de error, y no agregarlo a la lista de modelos seleccionados
        return;
      }

      // Si se permite seleccionar un solo modelo, limpiar la lista de modelos seleccionados antes de agregar el nuevo modelo
      if (single) {
        selectedModels.clear();
        selectedFiles.clear();
      }
      // Si el archivo es válido, agregarlo a la lista de modelos seleccionados, utilizando un Map para evitar duplicados y permitir eliminar modelos fácilmente
      selectedModels.set(file.name, {
        name: file.name,
        size: file.size,
        extension: getExtension(file.name, validExtensions),
      });
      selectedFiles.set(file.name, file);
    });
    // Renderizar la lista de modelos seleccionados para mostrar los nuevos modelos agregados, y mostrar un mensaje de error en el hint si hubo archivos rechazados
    render();
    // Llamar a la función onChange si se proporcionó, para notificar que la lista de modelos seleccionados ha cambiado
    if (onChange) onChange();
    hint.textContent = rejected.length
      ? `${invalidMessage}${rejected.length > 1 ? "s" : ""}: ${rejected.join(", ")}`
      : "";
    fileInput.value = "";
  });

  // Función para renderizar la lista de modelos seleccionados, mostrando cada modelo con su nombre y un botón para eliminarlo de la lista
  function render() {
    list.replaceChildren();
    selectedModels.forEach((model) => { // Para cada modelo seleccionado, crear un elemento en la lista con el nombre del modelo y un botón para eliminarlo de la lista
      const item = document.createElement("li");
      item.className = "model-chip";

      const name = document.createElement("span"); // Crear un elemento para mostrar el nombre del modelo
      name.textContent = model.name; // Establecer el texto del elemento como el nombre del modelo
      name.title = model.name; // Establecer el título del elemento como el nombre del modelo para mostrarlo completo en caso de que el texto se trunque

      const removeButton = document.createElement("button"); // Crear un botón para eliminar el modelo de la lista de modelos seleccionados
      removeButton.className = "remove-model"; // Establecer la clase del botón para aplicar el css
      removeButton.type = "button"; // Establecer el tipo como button
      removeButton.setAttribute("aria-label", `Remove ${model.name}`); //Accesibilidad
      removeButton.textContent = "x"; // La x de borrar
      removeButton.addEventListener("click", () => { //Cuando clickas en la x
        selectedModels.delete(model.name); // Eliminar el modelo del Map de modelos seleccionados
        selectedFiles.delete(model.name); // Eliminar el archivo del Map de archivos seleccionados
        render(); // Volver a renderizar la lista de modelos seleccionados para reflejar el cambio
        if (onChange) onChange();
      });
      // Añadir el nombre del modelo y la x
      item.append(name, removeButton);
      list.append(item); // Añadir el elemento a la lista de modelos seleccionados
    });
  }
  // Retornar un objeto con los métodos para limpiar la selección, obtener los modelos seleccionados y obtener los archivos de los modelos seleccionados
  return {
    clear() {
      selectedModels.clear();
      selectedFiles.clear();
      hint.textContent = "";
      render();
      if (onChange) onChange();
    },
    values() {
      return Array.from(selectedModels.values());
    },
    files() {
      return Array.from(selectedFiles.values());
    },
    setDisabled(disabled) {
      addButton.disabled = disabled;
      fileInput.disabled = disabled;
    },
  };
}

// Función para manejar la exclusividad de selección entre modelos base y modelos personalizados en el formulario de transform
function wireTransformModelExclusivity() {
  // Seleccionar todos los inputs relacionados con los modelos base y sus opciones en el formulario de transform
  const baseInputs = Array.from(transformForm.querySelectorAll('input[name="transformModel"], input[name="transformModelSize"], input[name="transformExtension"], input[name="transformPrecision"]'));
  // Agregar un event listener a cada input para sincronizar el estado de selección entre modelos base y modelos personalizados cuando cambie su valor
  baseInputs.forEach((input) => {
    input.addEventListener("change", syncTransformSelectionState);
  });
  // Agregar un event listener a los modelos personalizados para sincronizar el estado de selección entre modelos base y modelos personalizados cuando cambie su valor
  syncTransformSelectionState();
}

// Función para habilitar la capacidad de deseleccionar un radio button al hacer clic en él nuevamente (necesario en transform)
function enableToggleableRadioGroup(selector) {
  // Seleccionar todos los inputs de tipo radio que coincidan con el selector proporcionado
  document.querySelectorAll(selector).forEach((input) => {
    // Agregar un event listener para almacenar el estado de selección del radio button antes de que se haga clic en él
    input.addEventListener("mousedown", () => {
      input.dataset.wasChecked = String(input.checked);
    });
    // Agregar un event listener para permitir deseleccionar el radio button si estaba seleccionado antes de hacer clic en él
    input.addEventListener("click", () => {
      if (input.dataset.wasChecked === "true") {
        input.checked = false; // Se desactiva
        input.dispatchEvent(new Event("change", { bubbles: true })); // Se dispara el evento change para notificar que el valor ha cambiado
      }
    });
  });
}

// Función para sincronizar el estado de selección entre modelos base y modelos personalizados en el formulario de transform
function syncTransformSelectionState() {
  // Determinar si hay algún modelo personalizado seleccionado en el formulario de transform
  const hasCustomModel = transformCustomModels.values().length > 0;
  // Determinar si hay algún modelo base seleccionado en el formulario de transform
  const baseModelSelected = Boolean(transformForm.querySelector('input[name="transformModel"]:checked'));
  // Deshabilitar los controles de modelos base si hay un modelo personalizado seleccionado
  const disableBaseControls = hasCustomModel;
  // Deshabilitar los controles de modelos personalizados si hay un modelo base seleccionado
  const disableCustomControls = baseModelSelected;

  // Habilitar o deshabilitar los inputs relacionados con los modelos base y sus opciones en el formulario de transform según el estado de selección
  transformForm
    .querySelectorAll('input[name="transformModel"], input[name="transformModelSize"], input[name="transformExtension"], input[name="transformPrecision"]')
    .forEach((input) => {
      // Habilitar o deshabilitar el input según si hay un modelo personalizado seleccionado
      input.disabled = disableBaseControls;
      // Si se están deshabilitando los controles de modelos base, también desmarcarlos para evitar que queden seleccionados sin estar disponibles
      if (disableBaseControls) {
        input.checked = false;
      }
    });

  // Habilitar o deshabilitar los controles de modelos personalizados según si hay un modelo base seleccionado
  transformCustomModels.setDisabled(disableCustomControls);
}


// Función para crear un selector personalizado de datasets (abre el sistema de ficheros)
function createCustomDatasetPicker({
  addButton,
  fileInput,
  list,
  hint,
  downloadCoco,
  subsetSize,
  copyImages,
  overwriteSubset,
}) {
  let selectedDataset = null; // Utilizamos una variable para almacenar el dataset seleccionado
  let selectedFile = null; // Utilizamos una variable para almacenar el archivo del dataset seleccionado

  addButton.addEventListener("click", () => { // Botón para mostrar el diálogo de selección de archivo para agregar un dataset personalizado
    if (selectedDataset) return;
    fileInput.click();
  });

  fileInput.addEventListener("change", () => { // Manejo de eventos para el input de archivo
    const file = fileInput.files[0]; // Obtener el archivo seleccionado (solo deja 1, por eso se eleige el primero)

    // Si no se seleccionó ningún archivo, no hacer nada
    if (!file) return;

    // Si el archivo seleccionado no es un archivo de dataset válido mostrar un mensaje de error
    if (!isValidDataset(file.name)) {
      hint.textContent = "Select a valid .yaml or .yml dataset file.";
      fileInput.value = ""; // Limpiar el input de archivo para permitir seleccionar otro archivo
      return;
    }

    // Si el archivo es válido
    selectedDataset = {
      name: file.name, // Almacenar el nombre del archivo del dataset seleccionado
      size: file.size, // Almacenar el tamaño del archivo del dataset seleccionado
      extension: getDatasetExtension(file.name), // Almacenar la extensión del archivo del dataset seleccionado (yaml o yml)
    };
    // Almacenar el archivo del dataset seleccionado para enviarlo al servidor posteriormente
    selectedFile = file;
    hint.textContent = ""; // Limpiar cualquier mensaje de error en el hint
    fileInput.value = ""; // Limpiar el input de archivo para permitir seleccionar otro archivo si se desea
    setCocoControlsAvailability(false); // SE DESHABILITAN LAS OPCIONES DE COCO!
    render();
  });

  // Función para renderizar el dataset seleccionado
  function render() {
    list.replaceChildren(); // Limpiar la lista de datasets antes de renderizar el dataset seleccionado

    // Si no hay ningún dataset seleccionado, mostrar el botón para agregar un dataset personalizado y no renderizar ningún elemento en la lista
    if (!selectedDataset) {
      addButton.hidden = false;
      return;
    }

    // Si hay un dataset seleccionado, crear un elemento en la lista con el nombre del dataset y un botón para eliminarlo de la selección
    const item = document.createElement("li"); // Crear un elemento para mostrar el dataset seleccionado
    item.className = "model-chip"; // Establecer la clase del elemento para aplicar el css

    const name = document.createElement("span"); // Crear un elemento para mostrar el nombre del dataset seleccionado
    name.textContent = selectedDataset.name; // Establecer el texto del elemento como el nombre del dataset seleccionado
    name.title = selectedDataset.name; // Establecer el título del elemento como el nombre del dataset seleccionado

    const removeButton = document.createElement("button"); // Crear un botón para eliminar el dataset de la selección
    removeButton.className = "remove-model"; // Establecer la clase del botón para aplicar el css
    removeButton.type = "button"; // Establecer el tipo como button
    removeButton.setAttribute("aria-label", `Remove ${selectedDataset.name}`); // Accesibilidad
    removeButton.textContent = "x"; // La x de borrar
    removeButton.addEventListener("click", () => { // Cuando clickas en la x para eliminar el dataset seleccionado
      selectedDataset = null; // Eliminar el dataset seleccionado
      selectedFile = null; // Eliminar el archivo del dataset seleccionado
      setCocoControlsAvailability(true); // Habilitar las opciones de COCO nuevamente al eliminar el dataset personalizado seleccionado
      render();
    });
    // Añadir el nombre del dataset y la x al elemento, y agregar el elemento a la lista de datasets seleccionados
    item.append(name, removeButton);
    list.append(item);
    addButton.hidden = true;
  }

  // Función para habilitar o deshabilitar las opciones relacionadas con COCO dependiendo de si hay un dataset personalizado seleccionado
  function setCocoControlsAvailability(enabled) {
    [downloadCoco, copyImages, overwriteSubset].forEach((checkbox) => {
      checkbox.disabled = !enabled; // Habilitar o deshabilitar el checkbox dependiendo de si hay un dataset personalizado seleccionado

      // Si se están deshabilitando las opciones de COCO, también desmarcarlas para evitar que queden seleccionadas sin estar disponibles
      if (!enabled) {
        checkbox.checked = false;
      }
    });
    // El input de tamaño del subset también se habilita o deshabilita dependiendo de si hay un dataset personalizado seleccionado
    subsetSize.disabled = !enabled;

    // Si se están deshabilitando el input de tamaño del subset, también limpiarlo para evitar que quede un valor ingresado sin estar disponible
    if (!enabled) {
      subsetSize.value = "";
    }
  }

  // Retornar un objeto con los métodos para limpiar la selección, obtener el dataset seleccionado y obtener el archivo del dataset seleccionado
  return {
    clear() {
      selectedDataset = null;
      selectedFile = null;
      hint.textContent = "";
      fileInput.value = "";
      setCocoControlsAvailability(true);
      addButton.hidden = false;
      render();
    },
    value() {
      return selectedDataset;
    },
    file() {
      return selectedFile;
    },
  };
}

// Función para validar si un archivo tiene una extensión válida
function isValidModel(fileName, validExtensions) {
  return validExtensions.includes(getExtension(fileName, validExtensions)); // Validar si la extensión del archivo está dentro de las extensiones válidas para modelos personalizados
}

// Función para validar si un archivo tiene una extensión válida para datasets personalizados
function isValidDataset(fileName) {
  return [".yaml", ".yml"].includes(getDatasetExtension(fileName)); // Se comprueba que la extensión del archivo sea .yaml o .yml para considerar que es un dataset personalizado válido
}

// Función para obtener la extensión de un archivo de dataset personalizado, considerando solo .yaml o .yml como válidas
function getDatasetExtension(fileName) {
  const lowerName = fileName.toLowerCase(); // Convertir el nombre del archivo a minúsculas para hacer la comparación de extensiones sin importar mayúsculas o minúsculas
  return lowerName.endsWith(".yaml") ? ".yaml" : lowerName.endsWith(".yml") ? ".yml" : ""; // Retornar la extensión del archivo si es .yaml o .yml, o una cadena vacía si no es ninguna de las dos
}

// Función para obtener la extensión de un archivo, comparando con una lista de extensiones válidas y retornando la extensión encontrada o una cadena vacía si no se encuentra ninguna extensión válida
function getExtension(fileName, validExtensions) {
  const lowerName = fileName.toLowerCase(); // Convertir el nombre del archivo a minúsculas para hacer la comparación de extensiones sin importar mayúsculas o minúsculas
  return validExtensions.find((extension) => lowerName.endsWith(extension)) || ""; // Buscar en la lista de extensiones válidas y retornar la extensión encontrada o una cadena vacía si no se encuentra ninguna extensión válida
}

// Función para validar y normalizar el formato de una resolución ingresada
function normalizeResolution(value) {
  const compactValue = value.trim().toLowerCase().replace(/\s+/g, ""); // Eliminar espacios y convertir a minúsculas para normalizar
  // Permitir formatos como "640", "640x640" o "1280 x 720", validando que sean números o números separados por una "x"
  if (/^\d+$/.test(compactValue)) {
    return compactValue;
  }
  // Validar el formato de resolución con una expresión regular, permitiendo números separados por una "x" (por ejemplo, "640x640" o "1280x720")
  const match = compactValue.match(/^(\d+)x(\d+)$/);
  if (!match) return ""; // Si el formato no es válido, retornar una cadena vacía para indicar que no se pudo normalizar la resolución

  return `${match[1]}x${match[2]}`; // Retornar la resolución normalizada en formato "ancho x alto" (por ejemplo, "640x640" o "1280x720")
}
