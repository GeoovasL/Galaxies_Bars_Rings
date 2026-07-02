# RingGalaxiesAnalysis

  

# ***Proyecto Detección de Barras y Anillos.***

  

**Equipo 39**

  

*Integrantes:*

  

Cesar Benjamín Nájera Camilo - A01796663

  

Luis Ángel García Mata - A01795985

  

Franco Quintanilla Fuentes - A00826953

  

## Objetivos del Proyecto

  

El problema se aborda en dos tareas principales:

1.  **Tarea 1 (Clasificación binaria):** Distinguir entre galaxias **sin anillo** y galaxias con **anillo interno** (con o sin componente externo).

2.  **Tarea 2 (Regresión):** Estimar propiedades físicas como la **distancia del anillo al centro de la galaxia** ($r_{ring}$).

  

## Estructura del Proyecto

  

-  `data_download/` - Catálogos y notebooks de obtención de datos.

-  `catalogs/` - Catálogos base (`dataset.csv`, `MaNGA_rings.csv`) y el dataset filtrado (`catalogs/clasification/`).

-  `classification_data.ipynb` - Filtrado y combinación de catálogos, mapeo de etiquetas y creación del dataset de clasificación.

-  `ring_data_download.ipynb` - Descarga de recortes FITS desde `legacysurvey.org` (ver nota de compatibilidad en [Datos](#1-datos-data_download)).

-  `data/` - *(Ignorada en git)* imágenes FITS descargadas.

-  `eda/` - `eda_exploratory_analysis.ipynb`: distribuciones geométricas (RA, DEC), redshift, desbalance de clases.

-  `notebooks/` y `feature_engineering/` - Exploración previa al modelo final: baseline geométrico, modelos alternativos e ingeniería de features (radio del anillo por banda, candidatos de la Tarea 2).

-  `models/` - `modelo_final.ipynb` (modelo final Zoobot + Lupton, ver [Modelo final](#modelo-final)) y `modelos_finales_comparativas.ipynb` (comparativa de pruebas previas).

-  `scripts/` - Scripts de línea de comandos que consumen los outputs del notebook final (inferencia completa, medición geométrica, export del sitio). Ver [Scripts](#4-scripts-un-solo-comando).

-  `space/` - Demo desplegable como Hugging Face Space (Gradio). Ver [Demo pública](#demo-pública-hugging-face-space).

-  `docs/` - Sitio estático de revisión (GitHub Pages). Ver [Interfaz de revisión](#interfaz-de-revisión).

-  `outputs/` - *(Ignorada en git)* checkpoint, registros y gráficos generados al correr el notebook final.

-  `prediction_registry.py` - Registro auditable de predicciones (JSONL), reutilizable desde cualquier notebook o script.

  

## Configuración y Uso

  

Hay dos formas de levantar el entorno: con **Docker** (recomendado, reproducible) o con un **virtualenv local**.

  

### Opción A — Docker (recomendado)

  

El entorno está empaquetado en un `Dockerfile` multi stage con dos targets, porque lo único que cambia entre CPU y GPU es el wheel de `torch`:

  

```bash

# CPU — corre en cualquier máquina, sin GPU

docker  build  --target  cpu  -t  ringgalaxies:cpu  .

  

# GPU — requiere driver NVIDIA + NVIDIA Container Toolkit

docker  build  --target  gpu  -t  ringgalaxies:gpu  .

```

  

Ejecutar JupyterLab montando los datos locales y un volumen de caché para el encoder de HuggingFace (Zoobot lo descarga en runtime):

  

```bash

# CPU

docker  run  --rm  -p  8888:8888  \

-v "$(pwd)/data_download/data:/app/data_download/data" \

-v  "$(pwd)/outputs:/app/outputs"  \

-v hf-cache:/cache/hf \

ringgalaxies:cpu

  

# GPU (agrega --gpus all)

docker  run  --rm  --gpus  all  -p  8888:8888  \

-v "$(pwd)/data_download/data:/app/data_download/data" \

-v  "$(pwd)/outputs:/app/outputs"  \

-v hf-cache:/cache/hf \

ringgalaxies:gpu

```

  

Las imágenes FITS (`data_download/data/`) no se incluyen en la imagen: se montan como volumen. El target GPU usa CUDA 13.0 (`torch 2.12.0+cu130`); si tu driver necesita otra versión de CUDA, cambiá el `--index-url` del Dockerfile (`cu121`, `cu124`, etc.).

  

### Opción B — virtualenv local

  

Usar **Python 3.11–3.14** 

  

```bash

python  -m  venv  .venv

source  .venv/bin/activate

pip  install  -r  requirements.txt

  

# torch se instala aparte según CPU o GPU:

pip  install  torch==2.12.0  torchvision==0.27.0  \

--index-url https://download.pytorch.org/whl/cpu # CPU

#  o

pip  install  torch==2.12.0  torchvision==0.27.0  \

--index-url https://download.pytorch.org/whl/cu130 # GPU (CUDA 13.0)

```

  

> **Reproducibilidad:** las versiones del stack científico en `requirements.txt` están fijadas exactamente contra el entorno que produjo el F1 = 0.731. Si reentrenás en otra máquina y querés obtener el resultado, regenerá `requirements.txt` con `pip freeze` de ese entorno.

  

## Cómo reproducir el proyecto de punta a punta

  

Con el entorno ya levantado (Opción A o B de arriba), estos son los pasos en orden.

  

### 1. Datos (`data_download/`)

  

`models/modelo_final.ipynb` necesita dos cosas dentro de `data_download/`: el catálogo `classification_dataset.csv` y las imágenes en `data_download/data/*.fits`.

  

**Vía recomendada — dataset ya armado:**

  

Bajá el catálogo y las imágenes FITS ya listas desde Google Drive si es que no quieres ejecutar el script de data_download/:

  

**https://drive.google.com/drive/folders/1_Eo008LRk_LTZLAr3rgrceUKf_nIP7c1?usp=sharing**

  

Descomprimí el contenido respetando esta estructura:

  

```

data_download/

├── classification_dataset.csv

└── data/

└── *.fits

```


**Si solo necesitás reconstruir el catálogo** (sin descargar FITS, por ejemplo para ver cómo se combinan y filtran los catálogos base):


```bash

cd  data_download

jupyter  execute  classification_data.ipynb  # o corrida celda a celda en Jupyter

```


Esto regenera `data_download/catalogs/clasification/classification_dataset.csv` a partir de `catalogs/dataset.csv` y `catalogs/MaNGA_rings.csv`.

  

### 2. Análisis exploratorio (opcional)

  

```bash

jupyter  notebook  eda/eda_exploratory_analysis.ipynb

```

  

No es un prerrequisito del entrenamiento — documenta las decisiones de preprocesamiento (desbalance de clases, distribución de redshift, etc.) que después se usan en el modelo final.

  

### 3. Modelo final

  

```bash

jupyter  notebook  models/modelo_final.ipynb

```

  

Corré todas las celdas en orden. Requiere el dataset del paso 1 (`data_download/classification_dataset.csv` + `data_download/data/*.fits`). La primera corrida arma el cache `outputs/natural_cache_grz_320.npz` (~3-4 min sobre las 8.379 galaxias); las corridas siguientes lo reusan y arrancan directo del entrenamiento.

  

Al terminar, `outputs/` (ignorada en git) queda con:

  

| Archivo | Contenido |

|---|---|

|  `zoobot_base_natural.pt`  | Checkpoint entrenado (~335 MB) |

|  `zoobot_base_natural_result.json`  | Métricas finales + umbral óptimo |

|  `zoobot_base_natural_predictions.csv`  | Predicciones del test set |

|  `prediction_registry.jsonl`  | Registro auditable (ver [Registro de predicciones](#registro-de-predicciones)) |

|  `gradcam_examples.png`  | Grad-CAM: regiones que miró el modelo por predicción |

|  `fusion_scores.csv`  | Fusión con la señal geométrica clásica (confirma o contradice al modelo) |

|  `zoobot_base_eval_plots.png`  | Matriz de confusión, ROC, PR, F1 vs. umbral |

  

### 4. Scripts: un solo comando

  

Con `outputs/` ya generado (paso 3), un solo comando arma todo lo que necesita el sitio de revisión:

  

```bash

bash  scripts/build_review_site.sh

```

  

Encadena, en orden, los tres scripts de `scripts/`:

  

| Script | Qué hace |

|---|---|

|  `run_inference.py`  | Corre el modelo sobre las 8.379 imágenes del cache (no solo el test set) y amplía `outputs/prediction_registry.jsonl`  |

|  `compute_ellipses.py`  | Mide elipse + anillo candidato por imagen → `docs/ellipses.json`  |

|  `export_static_site.py`  | Exporta `docs/predictions.json` + `docs/img/*.jpg`  |

  

Si necesitás correr un paso puntual o con flags (`--limit`, `--size`, `--no-tta`), cada script se puede invocar suelto — están documentados en su propio docstring, por ejemplo:

  

```bash

python  scripts/export_static_site.py  --limit  400  --size  256  # solo las 400 más ambiguas, más liviano

```

  

## Registro de predicciones

  

El modelo final no guarda solo la etiqueta: cada predicción queda registrada con su contexto completo, de modo que un "anillo" / "sin anillo" nunca pierde la probabilidad, el umbral o la versión del modelo que lo generó.

  

Al correr la celda de evaluación de `models/modelo_final.ipynb` se anexa una línea por imagen a `outputs/prediction_registry.jsonl` (formato JSONL append-only, no se sobrescribe). Cada registro contiene:

  

| Campo | Descripción |

|-------|-------------|

|  `timestamp`  | Fecha/hora de ejecución (UTC, ISO 8601) |

|  `image`  | Identificador de la imagen FITS clasificada |

|  `prob_ring`  | Probabilidad predicha de la clase "con anillo" |

|  `threshold`  | Umbral aplicado para esa predicción |

|  `pred_label` / `pred_name`  | Etiqueta predicha (`0`/`1`) y su nombre |

|  `model_version`  | Versión del modelo (`zoobot-base-lupton@<commit-sha>`) |

|  `encoder`  | Backbone usado (`hf_hub:mwalmsley/zoobot-encoder-convnext_base`) |

|  `true_label` / `correct`  | Etiqueta real y acierto (solo en evaluación) |

  

La lógica vive en [prediction_registry.py](prediction_registry.py) (`log_predictions`), reutilizable desde cualquier notebook o script.

  

## Interfaz de revisión

  

Interfaz de **apoyo ** Ordena por **ambigüedad** (`|prob − umbral|`): los más dudosos primero, con filtros _dudosos primero_ / _solo dudosos_ / _solo confiables_ y banda ajustable. Ninguna variante corre el modelo: ambas leen el registro de predicciones.

  

### Sitio estático (sin backend), en local

  

Ya con `docs/` generado (paso 4 de arriba), para verlo en `http://localhost:8000`:

  

```bash

python  -m  http.server  -d  docs  8000

```

### Alternativa: app Gradio (Python), en local

  

[scripts/app.py](scripts/app.py) es la misma revisión servida por Python (Gradio), útil si más adelante querés sumar inferencia en vivo. Lee el `.npz` directo, sin paso de export. Para verla en `http://localhost:7860`:

  

```bash

python  scripts/app.py

```

  

> Ambas requieren haber corrido antes la celda de evaluación de `models/modelo_final.ipynb` (genera `outputs/prediction_registry.jsonl` + la caché de imágenes).

  

## Demo pública (Hugging Face Space)

  

[space/](space/) es una demo en vivo (Gradio) que corre el modelo sobre cualquier galaxia de Legacy Survey, dado un nombre de objeto, coordenadas o una URL del visor. Ver [space/README.md](space/README.md) para el detalle del pipeline de inferencia.

  

Requiere el checkpoint del paso 3 (`outputs/zoobot_base_natural.pt`) y una cuenta de Hugging Face con permiso de escritura. Para desplegar (desde la raíz del repo):

  

```bash

bash  space/deploy.sh

```

  

El script hace login, crea el Space si no existe, copia el checkpoint a `space/` y sube todo el contenido de la carpeta. Al terminar queda accesible en:

  

`https://huggingface.co/spaces/ProyectoIntegrador39/proyecto-integrador`

  

## Modelo final

  

`models/modelo_final.ipynb` es la versión aislada y verificada del mejor resultado de todas las pruebas hechas en `models/modelos_finales_comparativas.ipynb`.

  

-  **Encoder:** Zoobot-Base (`hf_hub:mwalmsley/zoobot-encoder-convnext_base`), preentrenado en morfología de galaxias de Legacy Survey. Fine-tune de `stages.2 + stages.3 + head`.

-  **Representación de imagen:** colorización Lupton natural (`make_lupton_rgb`, z→R r→G g→B, stretch=0.2, Q=8) sobre las 3 bandas `grz`, 320px, **sin** unsharp mask ni normalización por banda. Esto es lo que más subió el resultado: de F1=0.671 (preprocesado custom, fuera de distribución del preentrenamiento) a F1=0.731.

-  **Entrenamiento:** label smoothing, AMP en entrenamiento, inferencia en fp32, TTA (6 vistas: flips + rotaciones), early stopping por F1 de validación.

-  **Resultado (test set, n=1257):** Acc=0.893, Precision=0.768, Recall=0.697, **F1=0.731**, umbral óptimo=0.73.

-  **Interpretabilidad:** Grad-CAM (`scripts/gradcam.py`) muestra qué región de la imagen impulsó cada predicción. Fusión morfológica (`scripts/morphology_fusion.py`) contrasta la probabilidad del modelo con una señal radial clásica (estilo isofotas) y marca desacuerdos (`posible_falso_positivo`, `posible_anillo_perdido`).

  

## Recomendaciones para quien continúe el proyecto

  

-  Si no quieren gastar recursos y tiempo en descargar las imagenes .fits de los csv proporcionados, descarguen todo mediante el uso del drive. En caso de que no este disponible ejecuten el script en un VPS, para obtener los datos. 

-  **Revisar los 182 casos**: `posible_falso_positivo` y 263 `posible_anillo_perdido` (sobre 1257 del test set) son candidatos concretos para inspección manual, y podrían usarse como set de reetiquetado o hard examples para una segunda vuelta de fine-tuning.

-  **Auditar visualmente si los falsos positivos son barras/espirales/pseudoanillos**: `models/modelos_finales_comparativas.ipynb` (sección G, `audit_errors.csv`) ya identificó que buena parte de los falsos positivos del modelo anterior eran barras, brazos espirales cerrados o pseudoanillos confundidos con anillo real. Esa misma auditoría nunca se corrió sobre `modelo_final.ipynb` — es el primer lugar para mirar si se quiere subir el F1 de 0.731.

-  **Sumar una señal geométrica que distinga barra de anillo**: hoy `scripts/morphology_fusion.py` solo confirma o contradice "anillo" con el perfil radial. Agregar una métrica de asimetría azimutal (`σ_az(r)` sobre el perfil ya calculado en `scripts/galaxy_ellipse.py`) daría una forma barata de detectar específicamente los casos "es barra, no anillo" que hoy caen en `posible_falso_positivo`.

-  **Subir la resolución o ajustar el recorte** si el anillo/barra queda muy delgado o pegado al borde: `modelos_finales_comparativas.ipynb` (por eso el modelo final usa 320px). Si el cómputo lo permite, probar 384/448px o un recorte más ajustado al tamaño real de la galaxia, puede preservar mejor estructuras finas.

-  **Agregar una vista polar (desenrollada) al sitio de revisión**: los 6 modos de realce actuales (`Original/Percentil/Unsharp/Asinh/CLAHE/Estructuras` en `docs/app.js` y `space/enhance.py`) trabajan en el espacio cartesiano de la imagen. Una vista que desenrolle la imagen sobre la elipse ya ajustada (radio vs. ángulo, "unwrap" polar) convierte un anillo real en una banda horizontal continua y una barra en dos manchas opuestas — mucho más fácil de distinguir a ojo que en la imagen original, y complementa (no reemplaza) los modos existentes.
