import os
import requests


BASE_URL = os.getenv(
    "FLEET_API_URL",
    "http://127.0.0.1:8000"
)


def get_data(endpoint, params=None):

    response = requests.get(
        f"{BASE_URL}{endpoint}",
        params=params,
        timeout=10
    )

    response.raise_for_status()

    return response.json()


def post_data(endpoint, payload):

    response = requests.post(
        f"{BASE_URL}{endpoint}",
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    return response.json()