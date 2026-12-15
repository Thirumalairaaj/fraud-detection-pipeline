from contextlib import asynccontextmanager
import logging
from pydantic import BaseModel,Field,create_model
from typing import Optional, Union, Literal
from fastapi import FastAPI, HTTPException, Request, UploadFile, File
from fastapi import Response 
import os
from pathlib import Path
from contextlib import asynccontextmanager
import pandas as pd
import io

from src.clean import V_COLUMNS
from src.artifacts import loadEngine
from src.predict import predictProba, readTransactions, TooManyTransactions

logger = logging.getLogger(__name__)

MAX_BYTES = 50 * 1024 * 1024 #50 MB

Transaction = create_model(
    "Transaction",
    **{col: (float,Field(allow_inf_nan=False)) for col in V_COLUMNS},
    Amount=(float,Field(allow_in_nan=False)),
    id=(Optional[Union[int,str]],None)
)

class PredictRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1)

class Prediction(BaseModel):
    id: Optional[Union[str,int]] = None
    Fraud_probability: float
    Predicted_class: int

class PredictResponse(BaseModel):
    engine_name: str
    threshold: float 
    predictions: list[Prediction]

def createApp(engine_name=None,models_dir=None,max_batch: int=10_000, max_transactions: int=1_00_000) -> FastAPI:
    engine_name = engine_name or os.environ.get("ENGINE_NAME","engine_old_v1")
    models_dir = Path(models_dir or os.environ.get("MODELS_DIR","models"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine, meta = loadEngine(engine_name,models_dir)

        app.state.engine = engine
        app.state.meta = meta 
        logger.info("Loaded engine %s (threshold %.4f)", engine_name, meta["threshold"])

        yield 

    app = FastAPI(title="Fraud Prediction Engine",lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/model")
    def modelInfo(request: Request):
        meta = request.app.state.meta
        model_meta = {
            "name": meta["name"],
            "created_utc": meta["created_utc"],
            "data_source": meta["data_source"],
            "threshold": meta["threshold"],
            "n_features": len(meta["features"]),
            "test_metrics": meta["test_metrics"],
            "reference_fraud_share": meta["reference"]["fraud_share"],
            "sklearn_version": meta["sklearn_version"],
        }

        return model_meta

    @app.post("/predict/csv", response_model= None)
    def predictCSV(request: Request, file: UploadFile = File(...),output: Literal["csv"]="csv"):
        if not file.filename.endswith(".csv"):
            raise HTTPException(status_code=400,detail="Only .csv file is supported")

        #file.file.seek(0)
        raw = file.file.read(MAX_BYTES + 1)

        if len(raw) > MAX_BYTES:
            raise HTTPException(status_code=413,detail=f"File size exceeds {MAX_BYTES} bytes")

        try:
            df = readTransactions(raw,max_rows=max_transactions)
           
        except TooManyTransactions as e:
            raise HTTPException(status_code=413,detail=str(e))

        try:
            result = predictProba(request.app.state.engine,df)
    
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
    
        logger.info("Scored %d Transaction",len(df))

        if "id" in df.columns:
            result.insert(0,"id",df["id"].to_numpy())

        result = result.to_csv(index=False)
    
        response = Response(
            content=result,
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=predictions.csv"}
        )
    
        return response

    @app.post("/predict", response_model= PredictResponse)
    def predict(body: PredictRequest, request: Request):

        rows = body.transactions 
        if len(rows) > max_batch:
            raise HTTPException(status_code=413,detail=f"At most {max_batch} transaction per request")

        df = pd.DataFrame([r.model_dump(exclude={"id"}) for r in rows])

        try:
            result = predictProba(request.app.state.engine,df)

        except ValueError as exec:
            raise HTTPException(status_code=422, detail=str(exec))

        logger.info("Scored %d Transaction",len(df))

        response = PredictResponse(engine_name=request.app.state.meta["name"],
                                   threshold= float(request.app.state.meta["threshold"]),
                                   predictions=[
                                       Prediction(id=r.id,Fraud_probability=float(p),Predicted_class=int(c))
                                       for r,p,c in zip(rows, result["Fraud probability"],result["Predicted class"])
                                   ]
                                   )

        return response


    return app 

app = createApp()

