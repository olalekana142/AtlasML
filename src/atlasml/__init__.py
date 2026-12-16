"""AtlasML: a local-first fraud detection platform.

Local-first also means quiet: MLflow and Prefect both send anonymous usage
statistics to their makers by default. They are switched off here, before
either library is imported, so nothing about a run leaves the machine. Each
setting is only a default; set the variable yourself to override it.
"""

import os

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")   # a log line aimed at coding assistants
os.environ.setdefault("DO_NOT_TRACK", "true")
os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
