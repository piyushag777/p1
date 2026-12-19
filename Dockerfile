FROM python:3.14.2-slim-bookworm

WORKDIR /app

COPY . /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip

RUN python -m pip install --no-cache-dir -r requirement.txt

EXPOSE 5001

CMD ["python", "app.py"]