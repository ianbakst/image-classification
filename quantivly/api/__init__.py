"""Quantivly FastAPI application factory.

This module constructs the top-level :class:`fastapi.FastAPI` instance and
mounts all sub-routers under their canonical URL prefixes:

- ``/dataset``     — dataset browsing and download endpoints
- ``/model``       — architecture listing and training endpoints
- ``/trained-model`` — trained model listing and inference endpoints
- ``/workflow``    — workflow status and cancellation endpoints
"""

from fastapi import FastAPI

from quantivly.api.routers import data_router, model_router, trained_models_router, workflow_router

app = FastAPI(title="Quantivly")

app.include_router(data_router, prefix="/dataset")
app.include_router(model_router, prefix="/model")
app.include_router(trained_models_router, prefix="/trained-model")
app.include_router(workflow_router, prefix="/workflow")
