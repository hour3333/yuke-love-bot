FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY bot.py ai_service.py database.py config.py ./
COPY --chmod=755 start.sh ./start.sh

VOLUME ["/app/data"]

CMD ["./start.sh"]
