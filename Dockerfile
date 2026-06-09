# Use a slim Python base image
FROM python:3.11-slim

# Avoid Python writing .pyc files & enable unbuffered logs
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# System deps for OpenCV, InsightFace, etc.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    ffmpeg \
    libsm6 \
    libxext6 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Workdir
WORKDIR /app

# Copy requirements first (for better layer caching)
COPY requirements.txt /app/requirements.txt

# Install Python deps
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project
COPY . /app

# Make sure model file is present (already copied by previous line)
# COPY model_file.h5 /app/model_file.h5

# Expose Flask port
EXPOSE 8090

# Default command is just a placeholder, real commands are set in docker-compose
CMD ["bash", "-c", "echo 'Use docker-compose to start services' && sleep infinity"]
