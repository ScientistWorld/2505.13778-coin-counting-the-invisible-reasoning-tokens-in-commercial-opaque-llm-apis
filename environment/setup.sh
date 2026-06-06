#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -e

uv pip install --system \
  "torch>=2.0.0" \
  "numpy>=1.24.0" \
  sentence-transformers==4.0.2 \
  transformers==4.51.3 \
  datasets==3.5.0 \
  faiss-cpu==1.10.0 \
  scikit-learn==1.6.1 \
  "tqdm>=4.60.0"
