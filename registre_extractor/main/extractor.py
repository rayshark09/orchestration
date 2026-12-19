import csv
import os
import json
import re
import math
import base64
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, create_model
from google import genai
from google.genai import types
from openai import OpenAI

from fastapi import FastAPI, HTTPException

from pathlib import Path
from dotenv import load_dotenv

from openai import OpenAI
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=env_path)


ColumnType = Literal["string", "number", "boolean", "date"]
ALLOWED_TYPES: set[str] = {"string", "number", "boolean", "date", "heure"}


def normalize_schema(schema_map: dict[str, str]) -> list[tuple[str, ColumnType]]:
    """
    Valide et normalise un schéma sous forme {"nom_header": "type", ...}
    en liste ordonnée de tuples (header, type).
    """
    if not isinstance(schema_map, dict) or not schema_map:
        raise ValueError("Le schéma doit être un dictionnaire non vide {nom_header: type}.")

    normalized: list[tuple[str, ColumnType]] = []
    for raw_header, raw_type in schema_map.items():
        if not isinstance(raw_header, str) or not raw_header.strip():
            raise ValueError("Chaque clé du schéma doit être un nom d'en-tête non vide.")
        col_type = raw_type if raw_type in ALLOWED_TYPES else "string"
        normalized.append((raw_header.strip(), col_type))  # type: ignore[arg-type]

    return normalized


def coerce_value(value: object, col_type: str):
    """Vérifie/convertit une valeur selon col_type ; retourne None si non conforme."""
    if value is None:
        return None

    if col_type == "number":
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            return value if math.isfinite(value) else None
        if isinstance(value, str):
            cleaned = re.sub(r"(?i)\b(fcfa|cfa|f|eur|usd)\b", "", value).strip()
            cleaned = cleaned.strip().replace(" ", "").replace("\u202f", "")
            cleaned = cleaned.lower()
            cleaned = re.sub(r"(?i)\b(fcfa|cfa|f|eur|usd)\b", "", cleaned).strip()
            cleaned = cleaned.replace(",", ".")
            if not cleaned:
                return None
            try:
                num = float(cleaned)
                return int(num) if num.is_integer() else num
            except ValueError:
                return None
        return None

    if col_type == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            low = value.strip().lower()
            if low in {"true", "oui", "yes", "1", "vrai", "payé", "paye"}:
                return True
            if low in {"false", "non", "no", "0", "faux", "crédit", "credit", "impayé"}:
                return False
        return None

    # col_type == "string"
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        s = value.strip()
        return s if s else None
    return None


def sanitize_rows(rows: list[dict], columns: list[tuple[str, ColumnType]]) -> list[dict]:
    """Parcourt les lignes et garantit que chaque champ respecte le type déclaré ou vaut None."""
    clean_rows: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        clean_row: dict = {}
        for header, col_type in columns:
            clean_row[header] = coerce_value(row.get(header), col_type)
        clean_rows.append(clean_row)
    return clean_rows


def _build_row_model(columns: list[tuple[str, ColumnType]]) -> type[BaseModel]:
    type_map = {
        "string": str | None,
        "number": float | int | None,
        "boolean": bool | None,
        "date": str | None,
    }
    fields: dict[str, tuple[type, None]] = {}
    for header, col_type in columns:
        fields[header] = (type_map.get(col_type, str | None), None)
    return create_model("LedgerRow", **fields)


def openai_api_call(image_bytes, api_key, base_url, model,
                    prompt, mime_type, columns):
    b64_image = base64.b64encode(image_bytes).decode("utf-8")
    data_url = f"data:{mime_type};base64,{b64_image}"

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )

    completion = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": data_url},
                    },
                ],
            }
        ],
        response_format={"type": "json_object"},
        temperature=0,
    )

    content = completion.choices[0].message.content or "{}"
    parsed = json.loads(content)
    if hasattr(parsed, "error"):
        raise ValueError("L'image soumis n'est pas valide")
    sanitized = sanitize_rows(parsed, columns)

    return sanitized


def genai_api_call(image_bytes, api_key, model, prompt, mime_type,
                    columns):
    row_model = _build_row_model(columns)

    class LedgerExtraction(BaseModel):
        rows: list[row_model]

    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model=model,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=LedgerExtraction,
            temperature=0,
        ),
    )

    parsed = json.loads(response.text)
    print(parsed)
    if hasattr(parsed, "error"):
        raise ValueError("L'image soumis n'est pas valide")
    sanitized = sanitize_rows(parsed.get("rows", []), columns)

    return sanitized

def extract_ledger_rows(
    image_bytes: bytes,
    mime_type: str,
    schema_map: dict[str, str],
    sdk: Literal["genai", "openai"],
) -> dict:
    """
    Extrait les lignes d'une image de registre manuscrit selon un schéma {"header": "type"}.
    Retourne {"schema": {...}, "rows": [...]}.
    """

    columns = normalize_schema(schema_map)


    schema_dict = {header: col_type for header, col_type in columns}
    prompt = (
        "Tu extrais les lignes d'un registre manuscrit à partir d'une image.\n"
        "Si l'image n'est pas un registre, n'est pas un tableau exploitable ignore arrete tout et retourne le JSON suivant {error: \"cette image n'est pas un registre\"},\n"
        "Dans le cas ou l'image est un registre ou un tableau exploitable \n"
        f"Schéma cible (objet clé -> type) : {json.dumps(schema_dict, ensure_ascii=False)}\n"
        "Les colonnes sur l'image peuvent être dans un ordre différent du schéma ou partiellement "
        "mais si tu ne vois pas de header de colonne dans l'image considère que le schéma est ordonnée \n"
        "associe chaque valeur au bon nom de colonne selon le contexte de la colonne et de la ligne.\n"
        "Règles strictes :\n"
        "- Si l'image est un registre ou un tableau exploitable, retourne uniquement un JSON conforme au schéma demandé.\n"
        "- Respecte le type déclaré ('number' sans espace ni devise).\n"
        "- Pour les colonnes de type number ne mets aucun caractères autres que les nombres.\n"
        "- Si tu as des ambiguités pour choisir entre le 7 et le signe + dans le cas des nombres, privilegie le 7.\n"
        "- Le type date represente une date au format YYYY-MM-DD ou DD-MM-YYYY ou MM-DD-YYYY. \n"
        "- Le type heure c'est pour l'heure.\n"
        "- Si une ligne est raturé ou rayé de manière explicite ne la considère pas. \n"
        "- Si un mot est rayée dans le sens ou on exprime une erreur ne le considère pas non plus \n"
        "- Si une cellule est illisible, raturée, absente ou ambiguë, mets null. N'invente jamais rien.\n"
        "- Ignore les lignes vides ou les totaux généraux hors lignes de détail."
    )

    if sdk=="genai":
        sanitized = genai_api_call(image_bytes=image_bytes, 
            api_key=os.environ.get("GOOGLE_API_KEY"), model=os.environ.get("GMODEL"),
            prompt=prompt, mime_type=mime_type, columns=columns)
    if sdk=="openai":
        sanitized = openai_api_call(image_bytes=image_bytes, 
            api_key=os.environ.get("XAI_API_KEY"), base_url=os.environ.get("BASE_URL"),
            model=os.environ.get("OMODEL"), prompt=prompt, mime_type=mime_type, 
            columns=columns)
    return {
        "schema": schema_dict,
        "rows": sanitized,
    }


def write_results_to_csv(result: dict, output_path: str | Path = "out.csv") -> Path:
    """
    Écrit result={"schema": {"col": "type"}, "rows": [...]} dans un fichier CSV.
    Les valeurs None deviennent des cellules vides.
    """
    path = Path(output_path)
    schema = result.get("schema", {})
    rows = result.get("rows", [])

    if isinstance(schema, dict) and schema:
        headers = list(schema.keys())
    elif rows and isinstance(rows[0], dict):
        headers = list(rows[0].keys())
    else:
        headers = []

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            if not isinstance(row, dict):
                continue
            cleaned_row = {
                h: ("" if row.get(h) is None else row.get(h))
                for h in headers
            }
            writer.writerow(cleaned_row)

    return path