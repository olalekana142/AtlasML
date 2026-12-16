"""Entry point for the API server.

All of the application lives in `atlasml.serving.app`; this file only builds
it, so the server can be started with:

    uvicorn api.main:app --host 0.0.0.0 --port 8000

Interactive documentation is then available at http://localhost:8000/docs
"""

from atlasml.serving.app import create_app

app = create_app()
