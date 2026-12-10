#!/usr/bin/env bash
set -euo pipefail

python manage.py migrate --noinput
python manage.py collectstatic --noinput

if [ "${SEED_DEMO:-0}" = "1" ]; then
  python manage.py seed_demo
  # Simulated site history (4 sites, 12 scans). Built here so it ships with the deploy;
  # half density keeps the pipeline under the free plan's 512 MB. Skips if already present.
  if ! python manage.py shell -c "from core.models import Scan; import sys; sys.exit(0 if Scan.objects.filter(device_model__endswith='(simulated)').exists() else 1)"; then
    python manage.py seed_site_data --density 400
  fi
fi
