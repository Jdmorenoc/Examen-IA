# Proyecto de Detección de Objetos con YOLOv8 - Examen Final

## Descripción del Proyecto
Este proyecto consiste en un sistema de detección de objetos en tiempo real capaz de identificar dos categorías específicas: **Pikachu** (modelo/peluche) y **Control de Xbox**. Se ha utilizado la arquitectura **YOLOv8** de Ultralytics, entrenada con un dataset propio recolectado y etiquetado manualmente mediante la plataforma **Roboflow**.

La aplicación utiliza **OpenCV** para acceder a la cámara web del computador y realizar detecciones en tiempo real (Opción B del examen).

## Categorías Detectadas
El modelo está entrenado para reconocer las siguientes **2 clases**:
1.  **pikachu_model**: Figuras o peluches de Pikachu.
2.  **xbox_controller_model**: Controles de consola Xbox.

## Construcción del Dataset

### Recolección y Etiquetado
Las imágenes fueron tomadas por el estudiante y etiquetadas manualmente utilizando **Roboflow** en formato compatible con YOLO (archivos `.txt` con coordenadas normalizadas por cada imagen).

### División del Dataset
El dataset se dividió en tres conjuntos siguiendo las buenas prácticas de Machine Learning:

| Conjunto | Cantidad de Imágenes | Carpeta | Propósito |
| :--- | :---: | :--- | :--- |
| **Entrenamiento (Train)** | 27 | `train/` | Ajustar los pesos del modelo |
| **Validación (Valid)** | 3 | `valid/` | Evaluar rendimiento durante el entrenamiento y evitar sobreajuste |
| **Prueba (Test)** | 2 | `test/` | Evaluación final con datos no vistos |

La configuración de rutas se encuentra en el archivo `data.yaml`:
```yaml
path: .
train: train/images
val: valid/images
test: test/images

nc: 2
names:
  - pikachu_model
  - xbox_controller_model
```

## Entrenamiento del Modelo

### Parámetros de Entrenamiento
El entrenamiento se realizó utilizando el script `index.py` con los siguientes parámetros:

| Parámetro | Valor | Descripción |
| :--- | :---: | :--- |
| **Modelo Base** | `yolov8n.pt` | YOLOv8 Nano, preentrenado en COCO. Optimizado para velocidad en CPU |
| **Epochs** | 100 | Número de iteraciones completas sobre el dataset |
| **Tamaño de imagen (imgsz)** | 640 | Resolución de entrada para el modelo |
| **Batch size** | 2 | Imágenes procesadas simultáneamente por iteración |
| **Rotación (degrees)** | 15.0 | Augmentación: rotación aleatoria de hasta ±15° |
| **Volteo horizontal (fliplr)** | 0.5 | Augmentación: probabilidad del 50% de voltear la imagen horizontalmente |
| **Variación de brillo (hsv_v)** | 0.4 | Augmentación: variación aleatoria de brillo para mejorar robustez |
| **exist_ok** | True | Sobreescribir resultados anteriores en la misma carpeta |

Las técnicas de **Data Augmentation** (rotación, volteo, brillo) se aplicaron para aumentar la variedad del dataset durante el entrenamiento, mejorando la capacidad del modelo para detectar objetos en diferentes condiciones de ángulo e iluminación.

### Evidencia del Entrenamiento

#### Curvas de Pérdida y Métricas durante el Entrenamiento
La siguiente gráfica muestra la evolución de las pérdidas (box_loss, cls_loss, dfl_loss) y las métricas de rendimiento a lo largo de las 100 épocas de entrenamiento:

![Curvas de entrenamiento](runs/detect/xbox_controller_model/results.png)

#### Matriz de Confusión
La matriz de confusión muestra cómo el modelo clasifica cada objeto. Los valores en la diagonal representan las clasificaciones correctas:

![Matriz de confusión](runs/detect/xbox_controller_model/confusion_matrix.png)

#### Matriz de Confusión Normalizada
Versión normalizada que muestra los porcentajes de clasificación:

![Matriz de confusión normalizada](runs/detect/xbox_controller_model/confusion_matrix_normalized.png)

#### Curva Precision-Recall
La curva PR muestra la relación entre precisión y sensibilidad del modelo:

![Curva Precision-Recall](runs/detect/xbox_controller_model/BoxPR_curve.png)

#### Curva F1-Score
La curva F1 combina Precision y Recall en una sola métrica balanceada:

![Curva F1](runs/detect/xbox_controller_model/BoxF1_curve.png)

#### Ejemplos de Detecciones en Validación
Comparación entre las etiquetas reales (labels) y las predicciones del modelo (pred):

![Predicciones de validación](runs/detect/xbox_controller_model/val_batch0_pred.jpg)

#### Ejemplos de Imágenes de Entrenamiento
Muestra de imágenes utilizadas durante el entrenamiento con sus etiquetas:

![Batch de entrenamiento](runs/detect/xbox_controller_model/train_batch0.jpg)

## Métricas y Análisis de Resultados

### Métricas Generales
Basado en el entrenamiento de 100 épocas, se obtuvieron las siguientes métricas finales:

| Métrica | General | pikachu_model | xbox_controller_model |
| :--- | :---: | :---: | :---: |
| **Precision** | 0.992 | 0.998 | 0.987 |
| **Recall** | 1.000 | 1.000 | 1.000 |
| **mAP@50** | 0.995 | 0.995 | 0.995 |
| **mAP@50-95** | 0.676 | 0.682 | 0.670 |

### Explicación de las Métricas

-   **Precision (Precisión):** Es la proporción de detecciones positivas que fueron correctas. Un valor de **0.992** indica que el **99.2%** de las veces que el modelo predice un objeto, acierta. Es decir, casi no genera falsos positivos.

-   **Recall (Sensibilidad):** Es la proporción de objetos reales que fueron detectados correctamente. Un valor de **1.000** significa que el modelo fue capaz de encontrar **el 100%** de todos los objetos presentes en las imágenes de validación. No se le escapó ningún objeto.

-   **mAP@50 (Mean Average Precision al 50% IoU):** Es el promedio de la precisión media calculado con un umbral de Intersección sobre Unión (IoU) de 0.50. Un valor de **0.995** indica una excelente capacidad general del modelo para localizar y clasificar los objetos correctamente.

-   **mAP@50-95 (Mean Average Precision al 50-95% IoU):** Es el promedio del mAP calculado en múltiples umbrales de IoU (desde 0.50 hasta 0.95, con incrementos de 0.05). Es la medida más exigente y completa, ya que evalúa la precisión del modelo en distintos niveles de exactitud en la localización del objeto. Un valor de **0.676** indica un buen rendimiento incluso con requisitos estrictos de localización.

## Implementación de la Aplicación (Opción B - Detección en Tiempo Real)
Se implementó una aplicación en Python utilizando **OpenCV** que accede a la cámara web y detecta los objetos en tiempo real.

El archivo `prueba.py` carga el modelo entrenado (`best.pt`) y utiliza `cv2.VideoCapture(0)` para capturar fotogramas de la cámara. Cada fotograma se pasa al modelo YOLO para realizar la inferencia, y los resultados anotados (con cuadros delimitadores y nombres de clase) se muestran en una ventana en vivo.

Parámetros de detección utilizados:
-   **conf=0.5**: Umbral de confianza del 50% para filtrar detecciones poco confiables.
-   **iou=0.45**: Umbral de Non-Maximum Suppression para eliminar cuadros duplicados.

## Instrucciones de Ejecución

### 1. Crear entorno virtual e instalar dependencias
Asegúrate de tener Python instalado y ejecuta los siguientes comandos:
```bash
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Entrenamiento (Opcional)
Si deseas volver a entrenar el modelo con el dataset actual:
```bash
.\.venv\Scripts\python.exe index.py
```
> **Nota:** No es necesario volver a entrenar. El modelo ya entrenado se encuentra en `runs/detect/xbox_controller_model/weights/best.pt`.

### 3. Detección en Tiempo Real
Para ejecutar la aplicación y detectar objetos usando la cámara web:
```bash
.\.venv\Scripts\python.exe prueba.py
```
Presiona la tecla **`q`** sobre la ventana de la cámara para cerrar la aplicación.

## Archivos Principales
| Archivo / Carpeta | Descripción |
| :--- | :--- |
| `data.yaml` | Configuración de rutas del dataset y clases |
| `index.py` | Script de entrenamiento del modelo |
| `prueba.py` | Aplicación de detección en tiempo real con OpenCV |
| `requirements.txt` | Dependencias de Python necesarias |
| `yolov8n.pt` | Modelo base preentrenado (YOLOv8 Nano) |
| `train/` | Imágenes y etiquetas de entrenamiento (27 imágenes) |
| `valid/` | Imágenes y etiquetas de validación (3 imágenes) |
| `test/` | Imágenes y etiquetas de prueba (2 imágenes) |
| `runs/detect/xbox_controller_model/` | Resultados del entrenamiento, métricas y gráficas |
| `runs/detect/xbox_controller_model/weights/best.pt` | Modelo final entrenado (mejores pesos) |

## Arquitectura del Sistema
```
Cámara Web → OpenCV (captura) → YOLOv8 (inferencia) → Anotación → Visualización
```
1.  **Captura:** `cv2.VideoCapture(0)` captura fotogramas de la cámara en tiempo real.
2.  **Preprocesamiento:** YOLO redimensiona cada fotograma a 640x640 píxeles.
3.  **Inferencia:** El modelo YOLOv8 Nano procesa el fotograma y genera predicciones.
4.  **Post-procesamiento:** Se aplica Non-Maximum Suppression (NMS) para eliminar detecciones duplicadas.
5.  **Visualización:** Se dibujan los cuadros delimitadores y etiquetas sobre el fotograma original usando `results[0].plot()`.
