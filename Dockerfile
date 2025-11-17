# GPU-kompatibles TensorFlow-Image mit Python 3.10
FROM tensorflow/tensorflow:2.14.0-gpu

ENV TZ=Europe/Berlin
ENV DEBIAN_FRONTEND=noninteractive

# System-Tools installieren
RUN apt-get update && apt-get install -y \
    build-essential git curl unzip ffmpeg && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Pip & Poetry installieren
RUN pip install --upgrade pip
RUN pip install poetry

# Arbeitsverzeichnis
WORKDIR /app

# Poetry Dateien zuerst (Caching)
COPY pyproject.toml poetry.lock ./

# Keine virtuelle Umgebung in Docker
ENV POETRY_VIRTUALENVS_CREATE=false
RUN poetry install --no-interaction --no-root

# Projektdateien kopieren
COPY . .

# Standardstartbefehl (ggf. anpassen)
CMD ["python3", "src/multiclass_jamendo/main.py"]
