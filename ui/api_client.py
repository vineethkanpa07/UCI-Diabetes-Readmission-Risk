# api_client.py
# the client every streamlit panel uses to call the api
# if the api sends back an error or isn't running, it raises ApiError with a message we can show
import os

import httpx

# Where the FastAPI server runs. Set API_URL to change it.
DEFAULT_API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")


class ApiError(Exception):
    """The API returned an error or could not be reached."""


def error_message(response):
    """Turn an error response into a short readable message."""
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    if isinstance(detail, list):
        # 422 errors from FastAPI: a list of {"loc": [...], "msg": "..."}
        detail = "; ".join(f"{item['loc'][-1]}: {item['msg']}" for item in detail)
    return f"{response.status_code}: {detail or response.text}"


class ApiClient:
    def __init__(self, base_url=DEFAULT_API_URL, client=None):
        # Tests pass in FastAPI's TestClient so no real server is needed.
        self.client = client or httpx.Client(base_url=base_url, timeout=120)

    def request(self, method, path, **kwargs):
        try:
            response = self.client.request(method, path, **kwargs)
        except httpx.TransportError:
            raise ApiError(
                "Can't reach the API. Start it with: uvicorn main:app --reload"
            )
        if response.status_code >= 400:
            raise ApiError(error_message(response))
        return response.json()

    @staticmethod
    def without_none(params):
        """Drop filters that weren't picked, so they aren't sent at all."""
        return {name: value for name, value in params.items() if value is not None}

    # --- setup ---
    def health(self):
        return self.request("GET", "/health")

    def upload(self, filename, contents):
        return self.request("POST", "/upload", files={"file": (filename, contents, "text/csv")})

    def process(self):
        return self.request("POST", "/encounters/process")

    def train(self):
        return self.request("POST", "/train")

    # --- Rohan: patient lookup ---
    def lookup(self, **filters):
        return self.request("GET", "/encounters/lookup", params=self.without_none(filters))

    def get_encounter(self, encounter_id):
        return self.request("GET", f"/encounters/{encounter_id}")

    # --- Tommy: risk prediction ---
    def predict(self, features):
        return self.request("POST", "/predict", json=features)

    # --- Madhav: similar patients ---
    def cohort(self, **filters):
        return self.request("GET", "/cohort", params=self.without_none(filters))

    # --- Vineeth: model performance ---
    def metrics(self):
        return self.request("GET", "/metrics")

    def threshold(self, t):
        return self.request("GET", "/metrics/threshold", params={"t": t})

    def score_range(self, low, high):
        return self.request("GET", "/metrics/range", params={"low": low, "high": high})
