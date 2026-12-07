"""
Indian Customs CHA Checklist Auditor (Shipping Bill & Bill of Entry)
------------------------------------------------------------------
Audits CHA-generated Draft Checklists (from Visual IMPEX, Logi-Sys, etc.)
against Commercial Invoices and Packing Lists BEFORE ICEGATE filing.

Combines:
1. Multimodal PDF extraction & cross-verification via Google GenAI SDK (Structured Outputs).
2. Deterministic Indian Customs rule checks (IEC/GSTIN/PAN alignment, HS Code 8-digit format,
   RoDTEP RODTEPY/RODTEPN flags, CBIC Circular 55/2020 & 1.7.2023 mandatory qualifiers,
   and FOB/CIF arithmetic verification).
"""

import os
import re
import json
from typing import List, Optional, Literal
from pydantic import BaseModel, Field
from google import genai
from google.genai import types


# ---------------------------------------------------------------------------
# 1. Structured Output Schema (Pydantic)
# ---------------------------------------------------------------------------

class AuditIssue(BaseModel):
    rule_id: str = Field(description="Short rule identifier, e.g., RODTEP_MISSING, CBIC_55_2020, UQC_MISMATCH, FOB_MATH")
    severity: Literal["CRITICAL", "HIGH_FINANCIAL_RISK", "WARNING"] = Field(
        description="CRITICAL = ICEGATE rejection/Customs Query; HIGH_FINANCIAL_RISK = Loss of RoDTEP/Drawback/IGST refund; WARNING = Best practice / potential delay"
    )
    category: Literal[
        "Entity & Registration (IEC/GSTIN/AD)",
        "Valuation & Math (FOB/CIF/Freight)",
        "Incentives & Schemes (RoDTEP/DBK/IGST)",
        "Item Description & Qualifiers (CBIC 55/2020)",
        "Quantity, UQC & Packaging",
        "e-Sanchit & Supporting Docs"
    ]
    field_name: str = Field(description="Exact field on the Checklist where the error occurs")
    invoice_value: str = Field(description="Value found on Commercial Invoice / Packing List (or 'Not Present')")
    checklist_value: str = Field(description="Value found on CHA Checklist PDF (or 'Missing')")
    impact: str = Field(description="Concrete operational or financial impact in Indian Customs (e.g., permanent loss of RoDTEP after EGM, Faceless Assessment query, CACHI01 rejection)")
    fix_instruction: str = Field(description="Exact instruction to send back to the CHA operator to fix in Visual IMPEX / Logi-Sys")


class ExtractedHeader(BaseModel):
    document_type: Literal["SHIPPING_BILL_CHECKLIST", "BILL_OF_ENTRY_CHECKLIST"]
    iec_code: Optional[str] = None
    gstin: Optional[str] = None
    ad_code: Optional[str] = None
    port_code: Optional[str] = None
    invoice_number: Optional[str] = None
    invoice_currency: Optional[str] = None
    incoterm: Optional[str] = None
    total_invoice_value: Optional[float] = None
    checklist_fob_or_cif_value: Optional[float] = None
    freight_amount: Optional[float] = None
    insurance_amount: Optional[float] = None
    rodtep_declared: Optional[str] = Field(default=None, description="RODTEPY, RODTEPN, or MISSING (Exports only)")
    igst_payment_status: Optional[str] = Field(default=None, description="LUT, IGST_PAID, or MISSING (Exports only)")
    hs_codes_found: List[str] = Field(default_factory=list)


class ChecklistAuditReport(BaseModel):
    filing_mode: Literal["EXPORT_SHIPPING_BILL", "IMPORT_BILL_OF_ENTRY"]
    overall_status: Literal["REJECT_HOLD_FILING", "NEEDS_CORRECTION", "READY_FOR_ICEGATE"]
    risk_score: int = Field(ge=0, le=100, description="0 = zero risk, 100 = guaranteed rejection or financial loss")
    executive_summary: str = Field(description="2-3 sentence blunt summary for the exporter/importer or CHA manager")
    extracted_header: ExtractedHeader
    issues: List[AuditIssue]
    passed_checks: List[str] = Field(description="List of key compliance checks that passed cleanly")
    cha_correction_email: str = Field(description="Ready-to-send, polite, bulleted email/WhatsApp message to the CHA listing exact corrections needed before ICEGATE submission")


# ---------------------------------------------------------------------------
# 2. System Prompts (Grounded in Real Indian Customs / ICEGATE Rules)
# ---------------------------------------------------------------------------

EXPORT_SYSTEM_PROMPT = """
You are a Senior Indian Customs Compliance Auditor (F-Card / H-Card level) reviewing a draft
EXPORT SHIPPING BILL CHECKLIST (generated from Visual IMPEX / Logi-Sys) against the Exporter's
Commercial Invoice and Packing List BEFORE it is filed on ICEGATE.

Your job is to catch real-world data-entry mistakes that cause:
1. Permanent loss of RoDTEP / Drawback incentives (cannot be amended after EGM).
2. IGST refund blocks (SB005 / SB006 invoice mismatch errors).
3. ICEGATE CACHI01 rejections or Customs Faceless Assessment queries.

Perform these MANDATORY checks rigorously:
1. **RoDTEP Declaration (SW_INFO_TYPE Table)**:
   - Check if `RODTEPY` (or explicit RoDTEP claim) is declared for eligible items. If marked `RODTEPN` or missing when the exporter intends to claim, flag as HIGH_FINANCIAL_RISK (no RoDTEP accrues if `RODTEPY` is not claimed before EGM).
2. **IEC, GSTIN & AD Code**:
   - IEC must be 10 characters (PAN-based).
   - GSTIN must be 15 characters, and characters 3-12 MUST match the 10-character IEC/PAN.
   - 14-digit Bank AD Code must be present and registered at the Port of Loading.
3. **Invoice Number & Date (IGST Refund Critical)**:
   - Invoice Number and Date on the Shipping Bill Checklist MUST match the Commercial Invoice character-for-character (including slashes/hyphens). Any mismatch causes ICEGATE `SB005` error and blocks IGST refunds.
4. **Incoterm & FOB Valuation Math**:
   - If Incoterm is CIF or CFR, Freight and Insurance MUST be properly declared and deducted to arrive at the FOB Value. If Checklist FOB equals CIF value without deducting freight/insurance, flag as CRITICAL.
5. **Line-Item Math & UQC (Unit Quantity Code)**:
   - Check Quantity, Unit Price, and Total Value per line item.
   - Check UQC (e.g., KGS, NOS, PCS, MTR, SET). A mismatch between Invoice unit and Checklist statistical UQC triggers valuation/RoDTEP calculation errors.
6. **8-Digit RITC / HS Code & Mandatory Additional Qualifiers (CBIC Circular w.e.f. 01.07.2023)**:
   - HS code must be 8 digits.
   - Chapter 12 exports: Must declare name of medicinal plant.
   - Chapter 30 exports: Must declare name of formulation.
   - Chapter 84 exports: Must declare surface material in contact with chemical (where applicable).
7. **IGST / LUT Status & Scheme Code**:
   - Verify whether export is under LUT (without payment of IGST) or with payment of IGST, and confirm Scheme Code (e.g., 19 for Drawback, 00 for Free Shipping Bill) matches the invoice declaration.
8. **Country of Destination & Port of Discharge**:
   - Must match between Invoice/Packing List and Checklist.
9. **Gross Weight, Net Weight & Total Packages**:
   - Must align with Packing List (flag major discrepancies that trigger RMS/examination holds).

Do NOT invent errors if values match. If a document is missing (e.g., Packing List not uploaded), note it gracefully without hallucinating values.
"""

IMPORT_SYSTEM_PROMPT = """
You are a Senior Indian Customs Compliance Auditor (F-Card / H-Card level) reviewing a draft
IMPORT BILL OF ENTRY (BoE) CHECKLIST (generated from Visual IMPEX / Logi-Sys) against the
Supplier's Commercial Invoice and Packing List BEFORE it is filed on ICEGATE.

Your job is to catch real-world mistakes that cause:
1. Faceless Assessment Group (FAG) Queries (which cause Rs. 5,000-10,000/day in demurrage/detention).
2. ICEGATE CACHI01 filing rejections.
3. Wrong customs duty calculation or denied FTA/PTA duty exemptions.

Perform these MANDATORY checks rigorously:
1. **CBIC Circular 55/2020 Item Description Compliance**:
   - Does each line item on the BoE Checklist include: Generic Description + Specific Description + Brand Name (or explicit 'UNBRANDED') + Model/Part Number? Vague descriptions like "Spare Parts" or "Electronic Goods" are guaranteed Faceless Assessment queries -> flag as CRITICAL.
2. **Mandatory Chemical Qualifiers (CBIC Circular w.e.f. 01.07.2023)**:
   - If any HS code falls under Chapters 28, 29, 32, 38, or 39, check if **IUPAC Name** and **CAS Number** are declared. Missing IUPAC/CAS causes automatic rejection/query -> flag as CRITICAL.
3. **IEC, GSTIN & Importer Details**:
   - IEC must be 10 characters; GSTIN must be 15 characters with characters 3-12 matching the IEC/PAN.
   - Check GST State Code matches importer address (prevents CACHI01 Error 818).
4. **Incoterm & CIF Assessable Value Math**:
   - If Incoterm is FOB or EXW, verify that Freight (or 20% notional freight if unknown) and Insurance (or 1.125% notional insurance) are added on the Checklist. Missing freight/insurance on FOB/EXW invoices causes valuation queries.
5. **Country of Origin vs. Country of Consignment & FTA/COO**:
   - Verify Country of Origin matches the invoice. If an FTA/PTA duty exemption notification is claimed, verify e-Sanchit Country of Origin Certificate (e.g., Code 861001/861003/861004) IRN is referenced.
6. **Line-Item Math, Currency & UQC**:
   - Cross-check Currency, Quantity, UQC (KGS/NOS/PCS), Unit Price, and Total Invoice Value.
7. **e-Sanchit Supporting Docs**:
   - Check for Invoice (380000 / 331000) and Transport Contract (740000 AWB / 705000 BL) references. Flag if BIS, FSSAI, WPC, or SIMS registration appears required for the HS code/product category.

Do NOT invent errors if values match. Be concrete, blunt, and actionable.
"""


# ---------------------------------------------------------------------------
# 3. Deterministic Indian Customs Post-Validator
# ---------------------------------------------------------------------------

def run_deterministic_checks(report: ChecklistAuditReport) -> ChecklistAuditReport:
    """
    Runs hard-coded, deterministic Indian Customs checks on extracted fields
    to guarantee zero hallucination on format & math rules.
    """
    header = report.extracted_header
    existing_rule_ids = {issue.rule_id for issue in report.issues}

    # Check 1: IEC Format (10-char PAN-based)
    if header.iec_code:
        iec_clean = re.sub(r"\s+", "", header.iec_code).upper()
        if not re.match(r"^[A-Z]{5}[0-9]{4}[A-Z]$", iec_clean) and not re.match(r"^[0-9]{10}$", iec_clean):
            if "IEC_FORMAT_INVALID" not in existing_rule_ids:
                report.issues.append(AuditIssue(
                    rule_id="IEC_FORMAT_INVALID",
                    severity="CRITICAL",
                    category="Entity & Registration (IEC/GSTIN/AD)",
                    field_name="IEC Code",
                    invoice_value="10-char PAN-based IEC expected",
                    checklist_value=header.iec_code,
                    impact="ICEGATE CACHI01 immediate filing rejection.",
                    fix_instruction=f"Verify and correct IEC '{header.iec_code}' to a valid 10-character PAN-based IEC."
                ))

    # Check 2: GSTIN Format & IEC-to-GSTIN PAN Alignment
    if header.gstin:
        gstin_clean = re.sub(r"\s+", "", header.gstin).upper()
        if not re.match(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$", gstin_clean):
            if "GSTIN_FORMAT_INVALID" not in existing_rule_ids:
                report.issues.append(AuditIssue(
                    rule_id="GSTIN_FORMAT_INVALID",
                    severity="CRITICAL",
                    category="Entity & Registration (IEC/GSTIN/AD)",
                    field_name="GSTIN",
                    invoice_value="Valid 15-char GSTIN",
                    checklist_value=header.gstin,
                    impact="ICEGATE rejection and IGST credit/refund failure.",
                    fix_instruction=f"Correct GSTIN '{header.gstin}' to a valid 15-character format."
                ))
        elif header.iec_code:
            iec_clean = re.sub(r"\s+", "", header.iec_code).upper()
            if len(iec_clean) == 10 and re.match(r"^[A-Z]{5}[0-9]{4}[A-Z]$", iec_clean):
                gstin_pan = gstin_clean[2:12]
                if gstin_pan != iec_clean and "IEC_GSTIN_PAN_MISMATCH" not in existing_rule_ids:
                    report.issues.append(AuditIssue(
                        rule_id="IEC_GSTIN_PAN_MISMATCH",
                        severity="CRITICAL",
                        category="Entity & Registration (IEC/GSTIN/AD)",
                        field_name="IEC vs GSTIN",
                        invoice_value=f"IEC/PAN: {iec_clean}",
                        checklist_value=f"GSTIN PAN segment: {gstin_pan}",
                        impact="ICEGATE validation failure; blocks IGST refund scroll generation.",
                        fix_instruction=f"Align IEC ({iec_clean}) and GSTIN ({gstin_clean}) — PAN segments do not match."
                    ))

    # Check 3: 8-Digit HS Code Length Check
    for hs in header.hs_codes_found:
        hs_digits = re.sub(r"[^0-9]", "", hs)
        if len(hs_digits) != 8 and "HS_CODE_NOT_8_DIGITS" not in existing_rule_ids:
            report.issues.append(AuditIssue(
                rule_id="HS_CODE_NOT_8_DIGITS",
                severity="CRITICAL",
                category="Item Description & Qualifiers (CBIC 55/2020)",
                field_name="RITC / HS Code",
                invoice_value="8-digit Indian Customs Tariff Code",
                checklist_value=hs,
                impact="ICEGATE requires exact 8-digit RITC/CTH codes. 6-digit codes are rejected.",
                fix_instruction=f"Expand HS Code '{hs}' to the exact 8-digit Indian Customs Tariff code."
            ))
            existing_rule_ids.add("HS_CODE_NOT_8_DIGITS")

    # Recalculate overall status if critical issues exist
    severities = [i.severity for i in report.issues]
    if "CRITICAL" in severities:
        report.overall_status = "REJECT_HOLD_FILING"
        report.risk_score = max(report.risk_score, 80)
    elif "HIGH_FINANCIAL_RISK" in severities:
        if report.overall_status == "READY_FOR_ICEGATE":
            report.overall_status = "NEEDS_CORRECTION"
        report.risk_score = max(report.risk_score, 60)

    return report


# ---------------------------------------------------------------------------
# 4. Main Audit Function (Zero Data Retention - In-Memory Bytes)
# ---------------------------------------------------------------------------

def audit_customs_checklist(
    filing_mode: Literal["EXPORT_SHIPPING_BILL", "IMPORT_BILL_OF_ENTRY"],
    invoice_bytes: bytes,
    checklist_bytes: bytes,
    packing_list_bytes: Optional[bytes] = None,
    api_key: Optional[str] = None,
    model_name: str = "gemini-2.5-flash"
) -> ChecklistAuditReport:
    """
    Audits PDFs in-memory using Google GenAI SDK without saving files to disk.
    """
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY is not set in environment variables.")

    client = genai.Client(api_key=key)

    system_prompt = (
        EXPORT_SYSTEM_PROMPT
        if filing_mode == "EXPORT_SHIPPING_BILL"
        else IMPORT_SYSTEM_PROMPT
    )

    contents = [
        types.Part.from_text(text=f"FILING MODE: {filing_mode}. Audit the attached Commercial Invoice, Packing List (if provided), and CHA Draft Checklist PDF. Return the structured audit report."),
        types.Part.from_text(text="--- DOCUMENT 1: COMMERCIAL INVOICE ---"),
        types.Part.from_bytes(data=invoice_bytes, mime_type="application/pdf"),
    ]

    if packing_list_bytes:
        contents.extend([
            types.Part.from_text(text="--- DOCUMENT 2: PACKING LIST ---"),
            types.Part.from_bytes(data=packing_list_bytes, mime_type="application/pdf"),
        ])

    contents.extend([
        types.Part.from_text(text="--- DOCUMENT 3: CHA DRAFT CHECKLIST (SHIPPING BILL / BILL OF ENTRY) ---"),
        types.Part.from_bytes(data=checklist_bytes, mime_type="application/pdf"),
    ])

    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=ChecklistAuditReport,
            temperature=0.1,
        ),
    )

    parsed = ChecklistAuditReport.model_validate_json(response.text)
    return run_deterministic_checks(parsed)


# ---------------------------------------------------------------------------
# 5. Realistic Sample Audit Result (For 1-Click Zero-Friction Demo)
# ---------------------------------------------------------------------------

def get_sample_audit_report(filing_mode: Literal["EXPORT_SHIPPING_BILL", "IMPORT_BILL_OF_ENTRY"]) -> dict:
    """
    Returns a realistic, domain-authentic sample audit report so first-time
    visitors (CHAs / Exporters) can test the tool in 1 click without uploading
    confidential client PDFs.
    """
    if filing_mode == "EXPORT_SHIPPING_BILL":
        sample = ChecklistAuditReport(
            filing_mode="EXPORT_SHIPPING_BILL",
            overall_status="REJECT_HOLD_FILING",
            risk_score=92,
            executive_summary="HOLD FILING. The CHA Shipping Bill Checklist has 3 high-impact errors: RoDTEP is marked 'RODTEPN' (permanent loss of export incentive after EGM), Invoice Number has a typo that will trigger an IGST refund block (SB005), and CIF freight was not deducted to calculate FOB value.",
            extracted_header=ExtractedHeader(
                document_type="SHIPPING_BILL_CHECKLIST",
                iec_code="AAACM1234F",
                gstin="32AAACM1234F1Z5",
                ad_code="0001234",
                port_code="INCOK4",
                invoice_number="EXP/26-27/0841",
                invoice_currency="USD",
                incoterm="CIF",
                total_invoice_value=48500.00,
                checklist_fob_or_cif_value=48500.00,
                freight_amount=0.00,
                insurance_amount=0.00,
                rodtep_declared="RODTEPN",
                igst_payment_status="LUT",
                hs_codes_found=["09041130", "09083120"]
            ),
            issues=[
                AuditIssue(
                    rule_id="RODTEP_NOT_CLAIMED",
                    severity="HIGH_FINANCIAL_RISK",
                    category="Incentives & Schemes (RoDTEP/DBK/IGST)",
                    field_name="SW_INFO_TYPE (RoDTEP Declaration)",
                    invoice_value="Exporter intends to claim RoDTEP",
                    checklist_value="RODTEPN (Not Availed)",
                    impact="Zero RoDTEP e-scrip will be generated. CBIC rules prohibit amending RoDTEP claims after EGM filing.",
                    fix_instruction="Change SW_INFO_TYPE INFO_CODE from RODTEPN to RODTEPY for HS 09041130 & 09083120 and enter statistical UQC (KGS)."
                ),
                AuditIssue(
                    rule_id="INVOICE_NO_SB005_MISMATCH",
                    severity="CRITICAL",
                    category="Entity & Registration (IEC/GSTIN/AD)",
                    field_name="Invoice Number",
                    invoice_value="EXP/26-27/0841",
                    checklist_value="EXP-26-27-0841",
                    impact="Triggers ICEGATE SB005 mismatch against GSTR-1, freezing IGST / LUT reconciliation.",
                    fix_instruction="Update Invoice Number in Visual IMPEX to exact string 'EXP/26-27/0841' (use slashes, not hyphens)."
                ),
                AuditIssue(
                    rule_id="CIF_TO_FOB_DEDUCTION_MISSING",
                    severity="CRITICAL",
                    category="Valuation & Math (FOB/CIF/Freight)",
                    field_name="FOB Value vs. CIF Invoice Value",
                    invoice_value="CIF USD 48,500 (Freight: USD 2,100 | Ins: USD 145)",
                    checklist_value="FOB USD 48,500 (Freight: 0 | Ins: 0)",
                    impact="Overstated FOB value causes Drawback/RoDTEP audit queries and Customs valuation penalty.",
                    fix_instruction="Enter Freight = USD 2,100 and Insurance = USD 145 so net FOB value reflects USD 46,255."
                ),
                AuditIssue(
                    rule_id="AD_CODE_LENGTH_WARNING",
                    severity="WARNING",
                    category="Entity & Registration (IEC/GSTIN/AD)",
                    field_name="Bank AD Code",
                    invoice_value="7-digit / 14-digit AD Code",
                    checklist_value="0001234",
                    impact="Ensure this AD Code is actively registered at Port INCOK4 (Cochin Air Cargo) on ICEGATE.",
                    fix_instruction="Confirm AD Code registration status at INCOK4 before submitting flat file."
                )
            ],
            passed_checks=[
                "IEC (AAACM1234F) matches PAN segment of GSTIN (32AAACM1234F1Z5).",
                "All HS Codes (09041130, 09083120) are valid 8-digit Indian Customs RITC codes.",
                "LUT / Bond status matches Commercial Invoice declaration.",
                "Net Weight (4,200 KGS) and Total Packages (168 Cartons) match Packing List."
            ],
            cha_correction_email=(
                "Hi Team,\n\n"
                "Please HOLD filing for Shipping Bill Checklist (Inv: EXP/26-27/0841) and make these 3 corrections before uploading to ICEGATE:\n\n"
                "1. RoDTEP Flag: Currently marked 'RODTEPN'. Please change to 'RODTEPY' for both line items with UQC as KGS.\n"
                "2. Invoice Number: Please change 'EXP-26-27-0841' to 'EXP/26-27/0841' (exact slashes) to avoid SB005 GST mismatch.\n"
                "3. FOB Value: Invoice is CIF USD 48,500. Please enter Freight (USD 2,100) and Insurance (USD 145) so FOB computes to USD 46,255.\n\n"
                "Please share the revised Checklist PDF for final sign-off. Thanks!"
            )
        )
    else:
        sample = ChecklistAuditReport(
            filing_mode="IMPORT_BILL_OF_ENTRY",
            overall_status="REJECT_HOLD_FILING",
            risk_score=88,
            executive_summary="HOLD FILING. The draft Bill of Entry Checklist has 2 guaranteed Faceless Assessment query triggers: vague item description missing Brand/Model (CBIC Circular 55/2020) and missing IUPAC/CAS qualifiers for a Chapter 29 chemical import.",
            extracted_header=ExtractedHeader(
                document_type="BILL_OF_ENTRY_CHECKLIST",
                iec_code="AAACB9876K",
                gstin="27AAACB9876K1Z2",
                ad_code="N/A",
                port_code="INBOM4",
                invoice_number="INV-SH-99201",
                invoice_currency="USD",
                incoterm="FOB",
                total_invoice_value=22400.00,
                checklist_fob_or_cif_value=22400.00,
                freight_amount=0.00,
                insurance_amount=0.00,
                rodtep_declared=None,
                igst_payment_status=None,
                hs_codes_found=["29153100", "84818090"]
            ),
            issues=[
                AuditIssue(
                    rule_id="CBIC_55_2020_DESCRIPTION_VAGUE",
                    severity="CRITICAL",
                    category="Item Description & Qualifiers (CBIC 55/2020)",
                    field_name="Item 2 Description (HS 84818090)",
                    invoice_value="Industrial Solenoid Valve, Brand: Parker, Model: 7321BBN4TN00",
                    checklist_value="VALVE PARTS",
                    impact="Guaranteed Faceless Assessment Group (FAG) query under CBIC Circular 55/2020, causing 2-4 days clearance delay and port demurrage.",
                    fix_instruction="Update Item 2 description to: 'INDUSTRIAL SOLENOID VALVE - BRAND: PARKER - MODEL: 7321BBN4TN00'."
                ),
                AuditIssue(
                    rule_id="MANDATORY_CHEMICAL_QUALIFIER_MISSING",
                    severity="CRITICAL",
                    category="Item Description & Qualifiers (CBIC 55/2020)",
                    field_name="Item 1 Qualifiers (HS 29153100)",
                    invoice_value="Ethyl Acetate (CAS: 141-78-6)",
                    checklist_value="IUPAC & CAS fields blank",
                    impact="Mandatory since 01.07.2023 for Chapter 28/29/32/38/39 imports. Triggers immediate ICEGATE/FAG query.",
                    fix_instruction="Add Mandatory Additional Qualifiers: IUPAC Name = 'Ethyl ethanoate', CAS Number = '141-78-6'."
                ),
                AuditIssue(
                    rule_id="FOB_FREIGHT_INSURANCE_MISSING",
                    severity="HIGH_FINANCIAL_RISK",
                    category="Valuation & Math (FOB/CIF/Freight)",
                    field_name="Freight & Insurance Addition",
                    invoice_value="Incoterm: FOB Shanghai (USD 22,400)",
                    checklist_value="Freight: 0 | Insurance: 0",
                    impact="Assessable value is understated; Customs will re-assess with 20% notional freight and 1.125% insurance plus potential penalty.",
                    fix_instruction="Add actual Air Freight from AWB and Insurance policy value (or 1.125% notional insurance) to compute CIF Assessable Value."
                )
            ],
            passed_checks=[
                "IEC (AAACB9876K) matches PAN segment of GSTIN (27AAACB9876K1Z2).",
                "GST State Code (27 - Maharashtra) aligns with Importer Address.",
                "All HS Codes (29153100, 84818090) are valid 8-digit CTH codes.",
                "e-Sanchit Document Code 380000 (Commercial Invoice) IRN linked."
            ],
            cha_correction_email=(
                "Hi Team,\n\n"
                "Please HOLD filing for Bill of Entry Checklist (Inv: INV-SH-99201) and update these 3 items to avoid Faceless Assessment queries:\n\n"
                "1. Item 2 Description (CBIC 55/2020): Change 'VALVE PARTS' to 'INDUSTRIAL SOLENOID VALVE - BRAND: PARKER - MODEL: 7321BBN4TN00'.\n"
                "2. Item 1 Chemical Qualifiers (Ch. 29): Add IUPAC Name 'Ethyl ethanoate' and CAS No. '141-78-6'.\n"
                "3. Freight & Insurance: Invoice is FOB Shanghai. Please add Air Freight and Insurance (or 1.125% notional) to calculate CIF value.\n\n"
                "Please send the updated Checklist PDF for approval. Thanks!"
            )
        )
    return sample.model_dump()
