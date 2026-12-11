import io
import uuid
from typing import Any, Dict, Optional
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.analyzer import profile_dataframe, train_and_explain
from backend.sample_data import generate_sample_dataframe, get_sample_datasets_metadata

app = FastAPI(title="AutoInsight ML API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory store for active dataset sessions (keeps Render free tier lightweight)
SESSIONS: Dict[str, Dict[str, Any]] = {}
MAX_SESSIONS = 25


def _store_session(df: pd.DataFrame, filename: str) -> str:
    if len(SESSIONS) >= MAX_SESSIONS:
        oldest_key = next(iter(SESSIONS))
        del SESSIONS[oldest_key]
    session_id = str(uuid.uuid4())
    SESSIONS[session_id] = {"df": df, "filename": filename, "pipeline": None, "feature_cols": None}
    return session_id


class TrainRequest(BaseModel):
    session_id: str
    target_col: str


class PredictRequest(BaseModel):
    session_id: str
    inputs: Dict[str, Any]


@app.get("/")
def root():
    return {"status": "online", "service": "AutoInsight ML Engine"}


@app.get("/api/samples")
def list_samples():
    return {"samples": get_sample_datasets_metadata()}


@app.post("/api/load-sample/{sample_id}")
def load_sample(sample_id: str):
    try:
        df = generate_sample_dataframe(sample_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    meta = next((s for s in get_sample_datasets_metadata() if s["id"] == sample_id), {})
    session_id = _store_session(df, f"{sample_id}.csv")
    eda = profile_dataframe(df)

    default_target = meta.get("default_target", df.columns[-1])
    ml_result = train_and_explain(df, default_target)
    SESSIONS[session_id]["pipeline"] = ml_result.pop("_trained_pipeline")
    SESSIONS[session_id]["feature_cols"] = ml_result.pop("_feature_cols")
    SESSIONS[session_id]["default_row"] = ml_result["simulator"]["default_row"]

    return {
        "session_id": session_id,
        "filename": f"{sample_id}.csv",
        "columns": df.columns.tolist(),
        "eda": eda,
        "ml": ml_result,
    }


@app.post("/api/upload")
async def upload_csv(file: UploadFile = File(...), target_col: Optional[str] = Form(None)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    raw_bytes = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}")

    if df.shape[0] < 10 or df.shape[1] < 2:
        raise HTTPException(
            status_code=400, detail="CSV must contain at least 10 rows and 2 columns."
        )

    # Cap rows at 5,000 for instant interactive latency
    if len(df) > 5000:
        df = df.head(5000)

    session_id = _store_session(df, file.filename)
    eda = profile_dataframe(df)

    chosen_target = target_col if (target_col and target_col in df.columns) else df.columns[-1]
    try:
        ml_result = train_and_explain(df, chosen_target)
        SESSIONS[session_id]["pipeline"] = ml_result.pop("_trained_pipeline")
        SESSIONS[session_id]["feature_cols"] = ml_result.pop("_feature_cols")
        SESSIONS[session_id]["default_row"] = ml_result["simulator"]["default_row"]
    except ValueError as exc:
        ml_result = {"error": str(exc)}

    return {
        "session_id": session_id,
        "filename": file.filename,
        "columns": df.columns.tolist(),
        "eda": eda,
        "ml": ml_result,
    }


@app.post("/api/train")
def retrain_target(req: TrainRequest):
    session = SESSIONS.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session expired. Please reload or re-upload dataset.")

    df = session["df"]
    try:
        ml_result = train_and_explain(df, req.target_col)
        session["pipeline"] = ml_result.pop("_trained_pipeline")
        session["feature_cols"] = ml_result.pop("_feature_cols")
        session["default_row"] = ml_result["simulator"]["default_row"]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return {"ml": ml_result}


@app.post("/api/predict")
def predict_what_if(req: PredictRequest):
    session = SESSIONS.get(req.session_id)
    if not session or session.get("pipeline") is None:
        raise HTTPException(status_code=404, detail="No trained model active for this session.")

    row = dict(session["default_row"])
    for k, v in req.inputs.items():
        if k in row:
            row[k] = v

    input_df = pd.DataFrame([row])[session["feature_cols"]]
    pipeline = session["pipeline"]
    pred = pipeline.predict(input_df)[0]

    probabilities = None
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(input_df)[0]
        classes = pipeline.classes_.tolist()
        probabilities = [
            {"label": str(cls), "probability": round(float(p) * 100, 1)}
            for cls, p in zip(classes, probs)
        ]
        probabilities.sort(key=lambda x: x["probability"], reverse=True)

    return {
        "prediction": round(float(pred), 2) if isinstance(pred, (float, int)) else str(pred),
        "probabilities": probabilities,
    }