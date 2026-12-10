from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_whoami_has_instance_header():
    r = client.get("/whoami")
    assert r.status_code == 200
    assert r.headers["X-Instance"] == r.json()["instance"]


def test_crud_roundtrip():
    r = client.post("/items", json={"name": "pen", "price": 1.5, "quantity": 3})
    assert r.status_code == 201
    item = r.json()
    assert client.get(f"/items/{item['id']}").json()["name"] == "pen"
    r = client.put(f"/items/{item['id']}", json={"name": "pencil", "price": 1.0, "quantity": 1})
    assert r.json()["name"] == "pencil"
    assert any(i["id"] == item["id"] for i in client.get("/items").json())
    assert client.delete(f"/items/{item['id']}").status_code == 204
    assert client.get(f"/items/{item['id']}").status_code == 404


def test_validation_error():
    assert client.post("/items", json={"name": "", "price": -1}).status_code == 422
