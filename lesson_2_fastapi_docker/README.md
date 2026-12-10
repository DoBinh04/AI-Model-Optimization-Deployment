# Lesson 2 — Deploy FastAPI bằng Docker

## Kết quả nhanh

Đã build image và chạy API trong container. Mọi endpoint hoạt động, container ở trạng thái `healthy`.

```text
docker build -t fastapi-demo .          → image 235 MB (nén 56 MB)
docker run -d -p 8000:8000 fastapi-demo → Up (healthy), chạy bằng user thường appuser
pytest -q                               → 4 passed
```

Môi trường: Windows 11, Docker Desktop 4.102 (Engine 29.10.1, WSL 2 backend), Python 3.12 trong image.
Log kiểm tra: `docker_test_log.txt`.

## Bài làm đáp ứng yêu cầu nào?

| Yêu cầu | Đã làm | Nằm ở đâu | Kết quả |
|---|---|---|---|
| API bằng FastAPI | Có | `app/main.py` | `/`, `/health`, `/whoami`, CRUD `/items`, Swagger ở `/docs` |
| Đóng gói bằng Docker | Có | `Dockerfile`, `.dockerignore` | Build thành công |
| Deploy, chạy được | Có | `docker run` hoặc `docker-compose.yml` | Gọi API qua `localhost:8000`, mục Kết quả chạy |
| Kiểm thử | Có | `tests/test_api.py` | 4 passed |

## Các file cần xem

### `app/main.py` — API

| Endpoint | Method | Mô tả |
|---|---|---|
| `/` | GET | Lời chào, link docs |
| `/health` | GET | Trạng thái, version, uptime. Dùng cho Docker `HEALTHCHECK` |
| `/whoami` | GET | Container nào đang trả lời (hostname, pid, số request). Dùng ở Lesson 3 để thấy load balancing |
| `/items` | GET / POST | Liệt kê / tạo item (validate bằng Pydantic: `name` không rỗng, `price ≥ 0`) |
| `/items/{id}` | GET / PUT / DELETE | Đọc / sửa / xoá; không có thì trả 404 |

Mọi response có header `X-Instance` cho biết container nào xử lý request.

### `Dockerfile`

| Kỹ thuật | Lý do |
|---|---|
| `python:3.12-slim` | Image nền nhỏ |
| `COPY requirements.txt` + `pip install` **trước** `COPY app` | Tận dụng layer cache: sửa code không phải cài lại thư viện |
| `PIP_NO_CACHE_DIR`, `.dockerignore` | Image gọn, không chép test, cache, `.git` vào image |
| `USER appuser` | Không chạy bằng root |
| `HEALTHCHECK` gọi `/health` | `docker ps` hiển thị `(healthy)`; orchestrator biết container còn sống |
| `CMD uvicorn ... --host 0.0.0.0` | Lắng nghe mọi interface để map port ra ngoài được |

### Các file khác

| File | Vai trò |
|---|---|
| `docker-compose.yml` | Chạy bằng `docker compose up -d --build` |
| `requirements.txt`, `requirements-dev.txt` | Thư viện chạy / thư viện test |
| `tests/test_api.py` | Test bằng `TestClient` |

## Kết quả chạy

```text
$ docker run -d -p 8000:8000 --name api fastapi-demo
$ curl localhost:8000/health
{"status":"ok","version":"1.0.0","uptime_s":0.6}
$ curl -X POST localhost:8000/items -d '{"name":"book","price":12.5,"quantity":2}'
{"name":"book","price":12.5,"quantity":2,"id":1}
$ curl localhost:8000/items
[{"name":"book","price":12.5,"quantity":2,"id":1}]
$ curl localhost:8000/items/99
{"detail":"Item not found"} [HTTP 404]
$ curl -X POST localhost:8000/items -d '{"name":"","price":-1}'
[HTTP 422]
$ curl -i localhost:8000/whoami
x-instance: 0edf2636821c
{"instance":"0edf2636821c","hostname":"0edf2636821c","pid":1,"requests_served":7}
$ docker exec api whoami
appuser
$ docker ps
NAMES     IMAGE          STATUS                    PORTS
api       fastapi-demo   Up 22 seconds (healthy)   0.0.0.0:8000->8000/tcp
```

| Kiểm tra | Kết quả |
|---|---|
| Build image | Thành công: 235 MB trên đĩa, 56.1 MB nén |
| Container khởi động | API trả lời sau < 1 s; `HEALTHCHECK` báo `healthy` |
| CRUD | Tạo / đọc / liệt kê đúng; id không tồn tại → 404 |
| Validation | Dữ liệu sai (`name` rỗng, `price` âm) → 422 |
| Bảo mật | Process trong container chạy bằng `appuser`, không phải root |
| `pytest -q` | 4 passed: health, header instance, CRUD round-trip, validation |

## Cách chạy

```bash
# Docker
docker build -t fastapi-demo .
docker run -d -p 8000:8000 --name api fastapi-demo
curl localhost:8000/health          # Swagger UI: http://localhost:8000/docs
docker rm -f api

# hoặc docker compose
docker compose up -d --build
docker compose down

# không dùng Docker
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
pytest -q
```
