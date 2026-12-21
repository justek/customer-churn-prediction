from fastapi import FastAPI

app = FastAPI(title="Customer Churn Prediction API")


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}
