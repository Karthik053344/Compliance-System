"""
FastAPI Server for Indian Customs CHA Checklist Auditor
- Zero Data Retention: All uploaded PDFs are read into RAM and discarded after audit.
- Includes 1-Click Sample Audit endpoint for zero-friction public demos.
"""

import os
from typing import Optional, Literal
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from dotenv import load_dotenv

from compliance_agent import audit_customs_checklist, get_sample_audit_report

load_dotenv()

app = FastAPI(
    title="Indian Customs CHA Checklist Auditor",
    description="Pre-ICEGATE audit engine for Shipping Bill & Bill of Entry Checklists",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
async def serve_home():
    index_path = os.path.join(os.path.dirname(__file__), "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "api_key_configured": bool(os.environ.get("GEMINI_API_KEY")),
        "privacy_mode": "zero_data_retention_in_memory"
    }


@app.post("/api/sample-audit")
async def sample_audit(
    filing_mode: Literal["EXPORT_SHIPPING_BILL", "IMPORT_BILL_OF_ENTRY"] = Form("EXPORT_SHIPPING_BILL")
):
    """1-Click Demo endpoint: returns realistic Indian Customs audit results with zero uploads."""
    return JSONResponse(content=get_sample_audit_report(filing_mode))


@app.post("/api/audit")
async def run_audit(
    filing_mode: Literal["EXPORT_SHIPPING_BILL", "IMPORT_BILL_OF_ENTRY"] = Form(...),
    invoice_pdf: UploadFile = File(...),
    checklist_pdf: UploadFile = File(...),
    packing_list_pdf: Optional[UploadFile] = File(None),
):
    """
    Audits uploaded PDFs strictly in-memory (no disk writes, zero retention).
    """
    if not os.environ.get("GEMINI_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="Server GEMINI_API_KEY is not configured. Set it in your .env or Render environment variables."
        )

    for f in [invoice_pdf, checklist_pdf, packing_list_pdf]:
        if f and not f.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"File '{f.filename}' must be a PDF.")

    try:
        invoice_bytes = await invoice_pdf.read()
        checklist_bytes = await checklist_pdf.read()
        packing_bytes = await packing_list_pdf.read() if packing_list_pdf else None

        report = audit_customs_checklist(
            filing_mode=filing_mode,
            invoice_bytes=invoice_bytes,
            checklist_bytes=checklist_bytes,
            packing_list_bytes=packing_bytes,
        )
        return JSONResponse(content=report.model_dump())

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Audit failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=True)
