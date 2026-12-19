import base64
import logging
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from main.extractor import extract_ledger_rows, write_results_to_csv

logger = logging.getLogger(__name__)

SDK="genai"

app = FastAPI(title="registre_extractor MVP API")

# Autorise les appels depuis un front-end local ou une page de démo
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ExtractRequest(BaseModel):
    image_base64: str = Field(..., min_length=1)
    mime_type: str
    schema_map: dict[str, str] = Field(..., alias="schema")

    model_config = {"validate_by_name": True, "validate_by_alias":True}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract")
def extract(payload: ExtractRequest):
    raw_b64 = payload.image_base64
    if "," in raw_b64:
        raw_b64 = raw_b64.split(",", 1)[1]

    try:
        image_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"image_base64 invalide : {exc}") from exc

    try:
        results =  extract_ledger_rows(
            image_bytes=image_bytes,
            mime_type=payload.mime_type,
            schema_map=payload.schema_map,
            sdk=SDK
        )
            
        _ = write_results_to_csv(results)
        

        return results
    except ValueError as exc:
        logger.warning(
            "Value error",
            exc
        )
        raise HTTPException(
                    status_code=434,
                    detail=f"{type(exc).__name__}: {exc}",
                ) from exc
    except Exception as exc:
        logger.warning(
            "erreur à suivre",
            exc
        )
        raise HTTPException(status_code=435, detail=f"Erreur extraction : {exc}") from exc


if __name__ == "__main__":
    uvicorn.run("main.app:app", host="127.0.0.1", port=8000, reload=True)