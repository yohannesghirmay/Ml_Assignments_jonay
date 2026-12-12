
from app import app


def test_home():
    client = app.test_client()
    response = client.get("/")
    assert response.status_code == 200


def test_health():
    client = app.test_client()
    response = client.get("/health")
    assert response.status_code == 200


def test_prediction():
    client = app.test_client()

    response = client.post(
        "/predict",
        json={
            "features": [
                7.4, 0.7, 0.0, 1.9, 0.076,
                11.0, 34.0, 0.9978, 3.51,
                0.56, 9.4
            ]
        }
    )

    assert response.status_code == 200
    assert "predicted_quality" in response.json


def test_invalid_prediction():
    client = app.test_client()

    response = client.post(
        "/predict",
        json={"features": [7.4, 0.7]}
    )

    assert response.status_code == 400
