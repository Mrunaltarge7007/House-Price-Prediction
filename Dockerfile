FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project (includes pre-trained model/ artifacts)
COPY . .

# If model artifacts are missing, train them at build time.
RUN [ -f model/model.pkl ] || python src/train.py

EXPOSE 5000
ENV PORT=5000

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "app:app"]
