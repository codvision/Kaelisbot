FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY kaelisbot ./kaelisbot
RUN useradd -m bot && mkdir -p data logs && chown -R bot /app
USER bot
CMD ["python", "-m", "kaelisbot", "run"]
