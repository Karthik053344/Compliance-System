# CustomsCheck IN — Indian Customs CHA Checklist Auditor

A pre-ICEGATE compliance auditing tool that cross-checks **CHA Draft Checklists** (Shipping Bill / Bill of Entry from Visual IMPEX or Logi-Sys) against **Commercial Invoices & Packing Lists**.

## What It Catches (Real Indian Customs Pain Points)
- **RoDTEP Incentive Loss (`RODTEPY` vs `RODTEPN`)**: Flags missing RoDTEP declarations before EGM filing.
- **IGST Refund Blocks (`SB005`)**: Catches exact Invoice Number & Date mismatches between Commercial Invoice and Shipping Bill Checklist.
- **CBIC Circular 55/2020 & Mandatory Qualifiers**: Flags vague import descriptions missing Brand/Model, and missing IUPAC/CAS numbers for Chapter 28/29/32/38/39 chemical imports.
- **Valuation Math**: Flags CIF-to-FOB freight/insurance deduction errors (exports) and missing FOB freight/insurance additions (imports).
- **Deterministic Format Checks**: Validates 10-char PAN-based IEC, 15-char GSTIN-to-IEC PAN alignment, and 8-digit RITC/HS codes in pure Python.

## Quick Local Run
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your_api_key_here"   # On Windows PowerShell: $env:GEMINI_API_KEY="your_api_key_here"
uvicorn app:app --reload --port 8000
```
Open `http://localhost:8000` and click **1-Click Sample Audit** to test immediately.

## Free Public Deployment (Render)
1. Push these 5 files to a GitHub repo (do **not** commit `venv/`).
2. Create a new **Web Service** on Render connected to your repo.
3. Build Command: `pip install -r requirements.txt`
4. Start Command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
5. Add Environment Variable: `GEMINI_API_KEY`
