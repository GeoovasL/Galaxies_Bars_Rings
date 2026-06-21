# RingGalaxiesAnalysis

# ***Proyecto Detección de Barras y Anillos.***

**Equipo 39**

*Integrantes:*

Cesar Benjamín Nájera Camilo - A01796663

Luis Ángel García Mata - A01795985

Franco Quintanilla Fuentes - A00826953

## Objetivos del Proyecto

El problema se aborda en dos tareas principales:
1. **Tarea 1 (Clasificación binaria):** Distinguir entre galaxias **sin anillo** y galaxias con **anillo interno** (con o sin componente externo).
2. **Tarea 2 (Regresión):** Estimar propiedades físicas como la **distancia del anillo al centro de la galaxia** ($r_{ring}$).

## Estructura del Proyecto

- `catalogs/` - Contiene los catálogos base utilizados para el etiquetado y los datasets resultantes.
- `Data-Download/` - Scripts y cuadernos para la obtención de datos:
  - `ClasificationData.ipynb`: Filtrado y combinación de catálogos, mapeo de etiquetas (sin anillo vs. anillo interno) y creación del dataset final para la tarea de clasificación.
  - `RingDataDownload.ipynb`: Generación de recortes (cutouts) automatizados y descarga de imágenes astronómicas en formato FITS directamente de `legacysurvey.org`.
- `EDA/` - Análisis Exploratorio de Datos:
  - `eda_exploratory_analysis.ipynb`: Análisis profundo de distribuciones geométricas (RA, DEC), corrimiento al rojo (redshift $z$), desbalance de clases y definición de la estrategia de preprocesamiento.
- `data/` - *(Ignorada en git)* Directorio local donde se almacenan las imágenes FITS descargadas organizadas por clase.

## Configuración y Uso

Hay dos formas de levantar el entorno: con **Docker** (recomendado, reproducible) o con un **virtualenv local**.

### Opción A — Docker (recomendado)

El entorno está empaquetado en un `Dockerfile` multi stage con dos targets, porque lo único que cambia entre CPU y GPU es el wheel de `torch`:

```bash
# CPU — corre en cualquier máquina, sin GPU
docker build --target cpu -t ringgalaxies:cpu .

# GPU — requiere driver NVIDIA + NVIDIA Container Toolkit
docker build --target gpu -t ringgalaxies:gpu .
```

Ejecutar JupyterLab montando los datos locales y un volumen de caché para el encoder de HuggingFace (Zoobot lo descarga en runtime):

```bash
# CPU
docker run --rm -p 8888:8888 \
  -v "$(pwd)/data_download/data:/app/data_download/data" \
  -v "$(pwd)/outputs:/app/outputs" \
  -v hf-cache:/cache/hf \
  ringgalaxies:cpu

# GPU (agrega --gpus all)
docker run --rm --gpus all -p 8888:8888 \
  -v "$(pwd)/data_download/data:/app/data_download/data" \
  -v "$(pwd)/outputs:/app/outputs" \
  -v hf-cache:/cache/hf \
  ringgalaxies:gpu
```

Las imágenes FITS (`data_download/data/`) no se incluyen en la imagen: se montan como volumen. El target GPU usa CUDA 13.0 (`torch 2.12.0+cu130`); si tu driver necesita otra versión de CUDA, cambiá el `--index-url` del Dockerfile (`cu121`, `cu124`, etc.).

### Opción B — virtualenv local

Usar **Python 3.11–3.14** (el modelo final se entrenó con 3.14):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# torch se instala aparte según CPU o GPU:
pip install torch==2.12.0 torchvision==0.27.0 \
    --index-url https://download.pytorch.org/whl/cpu        # CPU
# o
pip install torch==2.12.0 torchvision==0.27.0 \
    --index-url https://download.pytorch.org/whl/cu130       # GPU (CUDA 13.0)
```

> **Reproducibilidad:** las versiones del stack científico en `requirements.txt` están fijadas exactamente contra el entorno que produjo el F1 = 0.731. Si reentrenás en otra máquina y querés clavar el resultado, regenerá `requirements.txt` con `pip freeze` de ese entorno.

### Ejecución del Pipeline

Se recomienda seguir el orden de los notebooks:
1. `data_download/classification_data.ipynb`
2. `eda/eda_exploratory_analysis.ipynb`
3. `data_download/ring_data_download.ipynb`
4. `models/modelo_final.ipynb` — modelo final (Zoobot + Lupton)

## Registro de predicciones

El modelo final no guarda solo la etiqueta: cada predicción queda registrada con su contexto completo, de modo que un "anillo" / "sin anillo" nunca pierde la probabilidad, el umbral o la versión del modelo que lo generó.

Al correr la celda de evaluación de `models/modelo_final.ipynb` se anexa una línea por imagen a `outputs/prediction_registry.jsonl` (formato JSONL append-only, no se sobrescribe). Cada registro contiene:

| Campo | Descripción |
|-------|-------------|
| `timestamp` | Fecha/hora de ejecución (UTC, ISO 8601) |
| `image` | Identificador de la imagen FITS clasificada |
| `prob_ring` | Probabilidad predicha de la clase "con anillo" |
| `threshold` | Umbral aplicado para esa predicción |
| `pred_label` / `pred_name` | Etiqueta predicha (`0`/`1`) y su nombre |
| `model_version` | Versión del modelo (`zoobot-base-lupton@<commit-sha>`) |
| `encoder` | Backbone usado (`hf_hub:mwalmsley/zoobot-encoder-convnext_base`) |
| `true_label` / `correct` | Etiqueta real y acierto (solo en evaluación) |

La lógica vive en [prediction_registry.py](prediction_registry.py) (`log_predictions`), reutilizable desde cualquier notebook o script.
