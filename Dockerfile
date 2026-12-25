FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir -r requirements.lock
COPY . /app
# 工作台默认只监听 127.0.0.1，容器内改为 0.0.0.0 以便端口映射
RUN sed -i 's/ThreadingHTTPServer(("127.0.0.1", args.port)/ThreadingHTTPServer(("0.0.0.0", args.port)/' scripts/workspace_server.py
EXPOSE 8600
CMD ["python", "scripts/workspace_server.py"]
