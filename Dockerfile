FROM python:3.11-slim

# libopus: discord.py encodes the bot's voice and decodes the call's with it (/voz).
# DejaVu: the font of the model score charts; the one in Pillow has no accented letters.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libopus0 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["python", "main.py"]
