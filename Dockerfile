FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1

# No necesitas libgl1 para este repo (eso era para visión), 
# pero dejamos una base limpia.
RUN apt-get update && apt-get install -y \
    git \
    git-lfs \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Instalar dependencias
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar el proyecto
COPY . .

# IMPORTANTE: Asegurar que las carpetas de datos existan
RUN mkdir -p data models

# Exponer el puerto de Hugging Face
EXPOSE 7860

# Aumentamos el timeout de Gunicorn porque la traducción de 12 recetas 
# puede tardar más de los 30 segundos por defecto.
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "app:app", "--timeout", "120"]