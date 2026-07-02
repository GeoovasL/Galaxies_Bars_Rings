#!/usr/bin/env bash
# Regenera todo lo que necesita el sitio de revisión, en el orden correcto:
#   1. run_inference.py       -> predicción para las 8.379 imágenes del cache
#   2. compute_ellipses.py    -> elipse + anillo candidato por imagen
#   3. export_static_site.py  -> docs/predictions.json + docs/img/*.jpg
#
# Requiere haber corrido antes models/modelo_final.ipynb una vez (deja
# outputs/natural_cache_grz_320.npz, outputs/zoobot_base_natural.pt y
# outputs/zoobot_base_natural_result.json).
#
# Uso (desde la raíz del repo):
#   bash scripts/build_review_site.sh
set -euo pipefail

python scripts/run_inference.py
python scripts/compute_ellipses.py
python scripts/export_static_site.py

echo "Listo. Previsualizar: python -m http.server -d docs 8000"
