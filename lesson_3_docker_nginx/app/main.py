"""FastAPI demo service: health check, instance info, in-memory CRUD cho "items".

Chạy local:   uvicorn app.main:app --reload
Chạy Docker:  docker build -t fastapi-demo . && docker run -p 8000:8000 fastapi-demo
Docs:         http://localhost:8000/docs
"""
import os
import socket
import time
from itertools import count
from threading import Lock

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

APP_VERSION = os.getenv("APP_VERSION", "1.0.0")
# INSTANCE_NAME giúp phân biệt các container khi chạy nhiều bản sau load balancer (lesson 3)
INSTANCE_NAME = os.getenv("INSTANCE_NAME", socket.gethostname())
STARTED_AT = time.time()

app = FastAPI(title="FastAPI Docker Demo", version=APP_VERSION)


class ItemIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    price: float = Field(..., ge=0)
    quantity: int = Field(1, ge=0)


class Item(ItemIn):
    id: int


_db: dict[int, Item] = {}
_ids = count(1)
_lock = Lock()
_request_count = 0


@app.middleware("http")
async def count_requests(request, call_next):
    global _request_count
    with _lock:
        _request_count += 1
    response = await call_next(request)
    response.headers["X-Instance"] = INSTANCE_NAME
    return response


@app.get("/")
def root():
    return {"message": "Hello from FastAPI in Docker", "docs": "/docs", "instance": INSTANCE_NAME}


@app.get("/health")
def health():
    return {"status": "ok", "version": APP_VERSION, "uptime_s": round(time.time() - STARTED_AT, 1)}


@app.get("/whoami")
def whoami():
    """Trả về container/instance đang phục vụ request -> kiểm tra load balancing."""
    return {"instance": INSTANCE_NAME, "hostname": socket.gethostname(), "pid": os.getpid(),
            "requests_served": _request_count}


@app.get("/items", response_model=list[Item])
def list_items():
    return list(_db.values())


@app.post("/items", response_model=Item, status_code=status.HTTP_201_CREATED)
def create_item(item: ItemIn):
    with _lock:
        new = Item(id=next(_ids), **item.model_dump())
        _db[new.id] = new
    return new


@app.get("/items/{item_id}", response_model=Item)
def get_item(item_id: int):
    if item_id not in _db:
        raise HTTPException(status_code=404, detail="Item not found")
    return _db[item_id]


@app.put("/items/{item_id}", response_model=Item)
def update_item(item_id: int, item: ItemIn):
    if item_id not in _db:
        raise HTTPException(status_code=404, detail="Item not found")
    _db[item_id] = Item(id=item_id, **item.model_dump())
    return _db[item_id]


@app.delete("/items/{item_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_item(item_id: int):
    if _db.pop(item_id, None) is None:
        raise HTTPException(status_code=404, detail="Item not found")
