import os
import sys
import threading
from typing import Optional
import re
import io
import traceback
import numpy as np

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels



# -----------------------------
# Qdrant (Vector Database)
# -----------------------------
QDRANT_URL = "https://4ebc6656-3ee6-4c10-8b24-48c95c51910f.us-east4-0.gcp.cloud.qdrant.io"
QDRANT_API_KEY = "API_KEY"
QDRANT_COLLECTION = "papers_kb"

qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


# -----------------------------
# Environment stability (must be early)
# -----------------------------
os.environ["NUMBA_DISABLE_JIT"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

print("Python executable:", sys.executable)
print("NUMBA_DISABLE_JIT =", os.environ.get("NUMBA_DISABLE_JIT"))

_transform_lock = threading.Lock()

# -----------------------------
# Monkey-patch llama_cpp so BERTopic does NOT try to load GGUF
# -----------------------------
try:
    import llama_cpp.llama as llama_mod

    class DummyLlama:
        """Minimal stand-in so BERTopic can unpickle without loading a GGUF."""
        def __init__(self, *args, **kwargs):
            self.model_path = kwargs.get("model_path", None)

        def __call__(self, *args, **kwargs):
            raise RuntimeError(
                "LLM-based representation is disabled in this API server. "
                "The BERTopic model is used only for topic inference."
            )

    llama_mod.Llama = DummyLlama
    print("Patched llama_cpp.Llama -> DummyLlama")
except ImportError:
    print("llama_cpp not installed; no patch needed (good).")

# -----------------------------
# FastAPI app
# -----------------------------
app = FastAPI(
    title="BERTopic Topic API",
    description="API to infer topics for text using a saved BERTopic model.",
    version="1.0.4-debug",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# -----------------------------
# Request/Response models
# -----------------------------
class RequestBody(BaseModel):
    text: str

class ResponseBody(BaseModel):
    topic_id: int
    topic_label: Optional[str] = None
    score: float
    explanation: str

class RagKeywordRequest(BaseModel):
    topic_id: int
    k: int = 5
    terms: Optional[List[str]] = None

class RagKeywordResponse(BaseModel):
    topic_id: int
    terms_used: List[str]
    examples: List[dict]
    debug: Dict[str, Any]

class ExtractTextResponse(BaseModel):
    meta: Dict[str, Any]
    text: str
    chars: int

class ExtractAndPredictResponse(BaseModel):
    meta: Dict[str, Any]
    extracted_chars: int
    topic_id: int
    topic_label: Optional[str] = None
    score: float
    explanation: str

# -----------------------------
# Numba safety
# -----------------------------
try:
    import numba
    numba.config.DISABLE_JIT = 1
    print("Forced numba.config.DISABLE_JIT = 1 ✅")
except Exception as e:
    print("Could not import/patch numba (ok):", repr(e))

# -----------------------------
# Model loading
# -----------------------------
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "./bert_trained_topic_model")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"MODEL_PATH does not exist: {MODEL_PATH}")

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")

print("Loading SentenceTransformer:", EMBEDDING_MODEL_NAME)
encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)
print("Embedding model loaded ✅")

print("Loading BERTopic model from:", MODEL_PATH)
topic_model: BERTopic = BERTopic.load(MODEL_PATH)
print("BERTopic model loaded ✅")

# -----------------------------
# Helpers
# -----------------------------
def get_topic_label(topic_id: int) -> Optional[str]:
    if topic_id == -1:
        return None
    words = topic_model.get_topic(topic_id)
    if not words:
        return None
    top_words = [w for (w, _weight) in words[:5]]
    return ", ".join(top_words)

def _clean_text(t: str) -> str:
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()

def extract_text_from_bytes(filename: str, data: bytes) -> Dict[str, Any]:
    ext = os.path.splitext((filename or "").lower())[1]
    meta: Dict[str, Any] = {"filename": filename, "ext": ext, "bytes": len(data)}
    text = ""

    if not data:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    try:
        # Plain text-like
        if ext in [".txt", ".md", ".csv", ".json", ".xml", ".yaml", ".yml", ".log"]:
            text = data.decode("utf-8", errors="ignore")

        # HTML
        elif ext in [".html", ".htm"]:
            try:
                from bs4 import BeautifulSoup
                soup = BeautifulSoup(data, "lxml")
                text = soup.get_text("\n")
                meta["html_engine"] = "bs4+lxml"
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"HTML extraction failed: {type(e).__name__}: {e}")

        # PDF
        elif ext == ".pdf":
            try:
                import fitz  # PyMuPDF
                doc = fitz.open(stream=data, filetype="pdf")
                pages = [doc.load_page(i).get_text("text") for i in range(doc.page_count)]
                text = "\n".join(pages)
                meta["pdf_engine"] = "pymupdf"
            except Exception:
                try:
                    from pypdf import PdfReader
                    reader = PdfReader(io.BytesIO(data))
                    pages = [(p.extract_text() or "") for p in reader.pages]
                    text = "\n".join(pages)
                    meta["pdf_engine"] = "pypdf"
                except Exception as e:
                    raise HTTPException(status_code=500, detail=f"PDF extraction failed: {type(e).__name__}: {e}")

            if len(text.strip()) < 30:
                meta["note"] = "Low extracted text; PDF may be scanned. Use OCR if needed."

        # DOCX
        elif ext == ".docx":
            try:
                from docx import Document
                doc = Document(io.BytesIO(data))
                text = "\n".join([p.text for p in doc.paragraphs])
                meta["docx_engine"] = "python-docx"
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"DOCX extraction failed: {type(e).__name__}: {e}")

        # RTF
        elif ext == ".rtf":
            try:
                from striprtf.striprtf import rtf_to_text
                text = rtf_to_text(data.decode("utf-8", errors="ignore"))
                meta["rtf_engine"] = "striprtf"
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"RTF extraction failed: {type(e).__name__}: {e}")

        # PPTX
        elif ext == ".pptx":
            try:
                from pptx import Presentation
                prs = Presentation(io.BytesIO(data))
                chunks = []
                for slide in prs.slides:
                    for shape in slide.shapes:
                        if hasattr(shape, "text"):
                            s = (shape.text or "").strip()
                            if s:
                                chunks.append(s)
                text = "\n".join(chunks)
                meta["pptx_engine"] = "python-pptx"
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"PPTX extraction failed: {type(e).__name__}: {e}")

        # XLSX
        elif ext in [".xlsx", ".xlsm"]:
            try:
                import pandas as pd
                xls = pd.ExcelFile(io.BytesIO(data))
                parts = []
                for sheet in xls.sheet_names:
                    df = xls.parse(sheet)
                    parts.append(f"--- Sheet: {sheet} ---\n{df.to_string(index=False)}")
                text = "\n\n".join(parts)
                meta["xlsx_engine"] = "pandas"
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"XLSX extraction failed: {type(e).__name__}: {e}")

        # Images -> OCR (optional deps)
        elif ext in [".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"]:
            try:
                from PIL import Image
                import pytesseract
                img = Image.open(io.BytesIO(data))
                text = pytesseract.image_to_string(img)
                meta["ocr"] = True
                meta["ocr_engine"] = "pytesseract"
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"OCR failed: {type(e).__name__}: {e}")

        else:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported file type: {ext}. Supported: pdf/docx/txt/html/rtf/pptx/xlsx/images."
            )

    except HTTPException:
        raise

    text = _clean_text(text)
    return {"meta": meta, "text": text, "chars": len(text)}

def _predict_from_text(text: str) -> ResponseBody:
    text = (text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text must not be empty.")

    try:
        # keep encoder warm + validate
        _ = encoder.encode([text], convert_to_numpy=True)

        with _transform_lock:
            dist = topic_model.approximate_distribution([text])

        if isinstance(dist, tuple):
            dist = dist[0]

        dist = np.asarray(dist)
        if dist.ndim == 1:
            dist = dist.reshape(1, -1)

        topic_id = int(dist[0].argmax())
        score = float(dist[0][topic_id])
        label = get_topic_label(topic_id)

        expl = (
            f"Most likely topic is {topic_id}"
            + (f" ('{label}')" if label else "")
            + f" with confidence {score:.3f}. "
            f"(Used approximate_distribution to avoid UMAP/Numba.)"
        )

        return ResponseBody(topic_id=topic_id, topic_label=label, score=score, explanation=expl)

    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal error: {type(e).__name__}: {e}")

# -----------------------------
# Endpoints
# -----------------------------
@app.post("/predict", response_model=ResponseBody)
def predict(body: RequestBody):
    return _predict_from_text(body.text)

# IMPORTANT: for your HTML FormData("text"=...)
@app.post("/predict_form", response_model=ResponseBody)
def predict_form(text: str = Form(...)):
    return _predict_from_text(text)

@app.post("/extract_text", response_model=ExtractTextResponse)
async def extract_text(file: UploadFile = File(...)):
    data = await file.read()
    res = extract_text_from_bytes(file.filename or "uploaded", data)
    return ExtractTextResponse(**res)

@app.post("/extract_and_predict", response_model=ExtractAndPredictResponse)
async def extract_and_predict(file: UploadFile = File(...)):
    data = await file.read()
    extracted = extract_text_from_bytes(file.filename or "uploaded", data)

    if extracted["chars"] < 10:
        raise HTTPException(status_code=400, detail="Not enough text extracted to predict a topic.")

    pred = _predict_from_text(extracted["text"])
    return ExtractAndPredictResponse(
        meta=extracted["meta"],
        extracted_chars=extracted["chars"],
        topic_id=pred.topic_id,
        topic_label=pred.topic_label,
        score=pred.score,
        explanation=pred.explanation,
    )

@app.post("/rag_keyword", response_model=RagKeywordResponse)
def rag_keyword(body: RagKeywordRequest):
    if qdrant is None:
        raise HTTPException(status_code=500, detail="Qdrant is not configured (missing QDRANT_URL/QDRANT_API_KEY).")

    topic_id = int(body.topic_id)
    k = int(body.k) if body.k and body.k > 0 else 5

    # terms: provided OR derived from BERTopic
    if body.terms:
        terms = [t.strip() for t in body.terms if t and t.strip()]
    else:
        words = topic_model.get_topic(topic_id) or []
        terms = [w for (w, _) in words[:8]]

    if not terms:
        return RagKeywordResponse(topic_id=topic_id, terms_used=[], examples=[], debug={"note": "No topic terms found"})

    flt = qmodels.Filter(
        should=[qmodels.FieldCondition(key="text", match=qmodels.MatchText(text=t)) for t in terms[:6]]
    )

    points, _ = qdrant.scroll(
        collection_name=QDRANT_COLLECTION,
        scroll_filter=flt,
        limit=min(500, max(50, k * 50)),
        with_payload=True,
        with_vectors=False,
    )

    examples = []
    for p in points[:k]:
        payload = p.payload or {}
        examples.append(
            {
                "doc_id": payload.get("doc_id"),
                "source_pdf": payload.get("source_pdf"),
                "text": (payload.get("text") or "")[:350],
            }
        )

    return RagKeywordResponse(
        topic_id=topic_id,
        terms_used=terms,
        examples=examples,
        debug={"collection": QDRANT_COLLECTION, "matched": len(points), "returned": len(examples)},
    )

# -----------------------------
# Local dev runner
# -----------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("bert_topic_api:app", host="0.0.0.0", port=8000, reload=False, workers=1)
