FROM python:3.14-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api ./api
COPY worker ./worker
COPY ml_model/model.py ./ml_model/model.py

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]