FROM python:3.11-slim

WORKDIR /usr/src
ENV PYTHONUTF8=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . ./urusov
EXPOSE 7860
CMD ["uvicorn", "urusov.app:app", "--host", "0.0.0.0", "--port", "7860"]
