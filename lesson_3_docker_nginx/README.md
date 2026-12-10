# Lesson 3 — Nhiều container từ một image + Nginx load balancer

## Kết quả nhanh

Repo dựa trên Lesson 2 (`app/`, `Dockerfile` giữ nguyên). Chạy 3 container API từ **cùng một image**, Nginx đứng trước
để route và cân bằng tải.

```text
docker compose up -d --build   → api1, api2, api3 (healthy, cùng image sha256:c3ccde3bca74) + nginx
30 request qua Nginx           → api1 / api2 / api3 = 33.3% / 33.3% / 33.3%
Dừng api2                      → 30/30 request vẫn thành công, chia đều cho api1 / api3
Bật lại api2                   → tự quay lại vòng round-robin
```

Môi trường: Windows 11, Docker Desktop 4.102 (Engine 29.10.1, Compose v5.8.1), Nginx 1.27-alpine.
Log kiểm tra: `docker_test_log.txt`.

## Bài làm đáp ứng yêu cầu nào?

| Yêu cầu | Đã làm | Nằm ở đâu | Kết quả |
|---|---|---|---|
| Dựa trên repo của buổi trước | Có | `app/`, `Dockerfile`, `tests/` lấy từ Lesson 2 | 4 test pass |
| Chạy nhiều container từ cùng 1 Docker image | Có | `docker-compose.yml` → `api1`, `api2`, `api3` | 3 container cùng image ID |
| Dùng Nginx để routing | Có | `nginx/nginx.conf`, service `nginx` | Nginx publish cổng 8080; các API chỉ mở cổng nội bộ |
| Load balancing | Có | `upstream fastapi_backend` (round-robin) | Chia đều 33.3% mỗi container |
| Thêm: failover | Có | `max_fails`, `proxy_next_upstream`, `proxy_connect_timeout` | Dừng 1 container, không request nào lỗi |

## Kiến trúc

```
                 ┌──────────► api1 (fastapi-demo:latest, INSTANCE_NAME=api1)
client ──:8080──► nginx ─────► api2 (fastapi-demo:latest, INSTANCE_NAME=api2)
                 └──────────► api3 (fastapi-demo:latest, INSTANCE_NAME=api3)
```

## Các file cần xem

### `docker-compose.yml`

* YAML anchor `x-api` khai báo chung `build: .` và `image: fastapi-demo:latest`, nên 3 service dùng **một image
  duy nhất**, chỉ khác biến môi trường `INSTANCE_NAME`.
* Các API chỉ `expose: 8000` (mạng nội bộ của compose). Từ bên ngoài chỉ vào được qua Nginx ở cổng 8080.
* Nginx mount `nginx/nginx.conf` dạng read-only.

### `nginx/nginx.conf`

| Cấu hình | Tác dụng |
|---|---|
| `upstream fastapi_backend { server api1:8000; ... }` | Round-robin qua 3 container. Docker DNS phân giải tên service ra IP container |
| `zone fastapi_backend 64k` | Chia sẻ trạng thái round-robin và trạng thái server lỗi giữa các worker process của Nginx |
| `max_fails=3 fail_timeout=10s` | Lỗi 3 lần thì tạm loại server khỏi vòng trong 10 s (passive health check) |
| `proxy_next_upstream error timeout http_502/503/504` | Request lỗi thì tự thử container khác; client không thấy lỗi |
| `proxy_connect_timeout 1s` | Phát hiện container chết nhanh (mặc định 60 s) |
| `keepalive 16` + `proxy_http_version 1.1` | Tái sử dụng kết nối tới backend |
| `add_header X-Upstream`, log `$upstream_addr` | Thấy được request đi tới container nào |
| `location = /nginx-health` | Health check của chính Nginx |

### `scripts/test_lb.py`

Gửi N request tới `/whoami` qua Nginx, đếm container nào trả lời, đo latency. Nếu chỉ một container trả lời thì báo
lỗi (load balancing không hoạt động).

## Kết quả chạy

### 1. Phân phối tải

```text
$ docker inspect --format {{.Image}} <container>
api1: sha256:c3ccde3bca74
api2: sha256:c3ccde3bca74
api3: sha256:c3ccde3bca74

$ python scripts/test_lb.py --n 30
Thứ tự phục vụ: api1 api2 api3 api1 api2 api3 api1 api2 api3 api1 api2 api3 ...

$ docker compose logs nginx
172.18.0.1 "GET /whoami HTTP/1.1" 200 -> 172.18.0.3:8000 (0.001 s)
172.18.0.1 "GET /whoami HTTP/1.1" 200 -> 172.18.0.4:8000 (0.002 s)
172.18.0.1 "GET /whoami HTTP/1.1" 200 -> 172.18.0.2:8000 (0.001 s)
```

### 2. Failover

| Tình huống | api1 | api2 | api3 | Request lỗi | Latency TB / max |
|---|---:|---:|---:|---:|---|
| Đủ 3 container | 10 (33.3%) | 10 (33.3%) | 10 (33.3%) | 0 / 30 | 7.3 ms / 55 ms |
| `docker compose stop api2` | 15 (50%) | – | 15 (50%) | **0 / 30** | 110 ms / 1008 ms |
| `docker compose start api2` | 10 (33.3%) | 10 (33.3%) | 10 (33.3%) | 0 / 30 | 10.4 ms / 51 ms |

Khi `api2` bị dừng, vài request đầu mất ~1 s, đúng bằng `proxy_connect_timeout`. Sau 3 lần lỗi (`max_fails=3`),
Nginx loại `api2` khỏi vòng; các request sau đi thẳng tới api1/api3. Bật lại thì `api2` tự quay lại vòng sau tối đa
`fail_timeout` = 10 s.

**Kết luận:** 3 container từ cùng image chạy song song sau Nginx. Tải được chia đều theo round-robin, và hệ thống vẫn
phục vụ bình thường khi 1 container chết.

## Cách chạy

```bash
docker compose up -d --build
docker compose ps
python scripts/test_lb.py --n 30
docker compose logs nginx | tail

# thử failover
docker compose stop api2 && python scripts/test_lb.py --n 30
docker compose start api2

docker compose down
```

* Đổi thuật toán cân bằng tải: thêm `least_conn;` hoặc `ip_hash;` (sticky theo IP client) vào khối `upstream`.
* Cách scale khác: một service `api` duy nhất + `docker compose up -d --scale api=3`. Nginx phân giải tên `api` ra
  nhiều IP khi khởi động. Cách 3 service riêng được chọn ở đây để thấy rõ từng container trong log.
