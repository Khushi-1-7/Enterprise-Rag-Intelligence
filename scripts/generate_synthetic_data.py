#!/usr/bin/env python3
"""Generate synthetic enterprise datasets for the RAG challenge."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

DATA = ROOT / "data"


def write_meta(path: Path, meta: dict) -> None:
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def make_pdf(path: Path, title: str, paragraphs: list[str]) -> None:
    c = canvas.Canvas(str(path), pagesize=letter)
    width, height = letter
    y = height - 72
    c.setFont("Helvetica-Bold", 14)
    c.drawString(72, y, title)
    y -= 28
    c.setFont("Helvetica", 11)
    for para in paragraphs:
        words = para.split()
        line = ""
        for word in words:
            test = f"{line} {word}".strip()
            if c.stringWidth(test, "Helvetica", 11) > width - 144:
                c.drawString(72, y, line)
                y -= 14
                line = word
                if y < 72:
                    c.showPage()
                    y = height - 72
                    c.setFont("Helvetica", 11)
            else:
                line = test
        if line:
            c.drawString(72, y, line)
            y -= 22
        if y < 72:
            c.showPage()
            y = height - 72
            c.setFont("Helvetica", 11)
    c.save()


def generate_pdfs() -> None:
    pdf_dir = DATA / "documents" / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    docs = [
        (
            "engineering_runbook_api.pdf",
            {
                "department": "engineering",
                "clearance": "confidential",
                "title": "API Platform Runbook",
            },
            [
                "API Platform Runbook — Acme Corp",
                "Production API cluster runs on Kubernetes with three availability zones. "
                "Standard deployment window is Tuesday 02:00–04:00 UTC with rollback SLA of 15 minutes.",
                "Incident P1 requires immediate paging of on-call SRE. Common causes include "
                "certificate expiry, upstream payment gateway timeouts, and Redis memory pressure.",
                "Monitoring dashboards: Grafana board API-PROD-01 tracks latency p95, error rate, and saturation.",
            ],
        ),
        (
            "hr_employee_handbook_2025.pdf",
            {
                "department": "hr",
                "clearance": "internal",
                "title": "Employee Handbook 2025",
            },
            [
                "Employee Handbook 2025",
                "Annual leave entitlement is 22 days for full-time employees, pro-rated for part-time staff.",
                "Remote work policy allows up to 3 days per week with manager approval.",
                "Performance reviews occur in Q1 and Q3. Bonus pool is tied to company EBITDA targets.",
            ],
        ),
        (
            "finance_quarterly_memo_q1.pdf",
            {
                "department": "finance",
                "clearance": "confidential",
                "title": "Q1 Financial Memo",
            },
            [
                "Q1 2025 Financial Memo — Confidential",
                "Revenue reached $42.7M (+8% YoY). Operating expenses were $31.2M driven by cloud infrastructure.",
                "EBITDA margin improved to 18.4%. Capital expenditure for data center expansion was $2.1M.",
                "Forecast for Q2 revenue: $44–46M assuming stable enterprise renewal rates.",
            ],
        ),
        (
            "public_product_overview.pdf",
            {
                "department": "public",
                "clearance": "public",
                "title": "Product Overview",
            },
            [
                "Acme Enterprise Suite — Public Overview",
                "Our platform offers document intelligence, workflow automation, and compliance tooling.",
                "Customers include Fortune 500 firms in healthcare, finance, and manufacturing.",
            ],
        ),
    ]

    for filename, meta, paragraphs in docs:
        pdf_path = pdf_dir / filename
        make_pdf(pdf_path, meta["title"], paragraphs)
        write_meta(pdf_path.with_suffix(".meta.json"), meta)


def generate_csv() -> None:
    struct_dir = DATA / "structured"
    struct_dir.mkdir(parents=True, exist_ok=True)

    employees = struct_dir / "employees.csv"
    with employees.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["employee_id", "name", "department", "role", "salary_band", "start_date"],
        )
        w.writeheader()
        w.writerows(
            [
                {"employee_id": "E1001", "name": "Priya Shah", "department": "engineering", "role": "Staff Engineer", "salary_band": "L5", "start_date": "2019-03-12"},
                {"employee_id": "E1002", "name": "James Chen", "department": "finance", "role": "FP&A Manager", "salary_band": "L4", "start_date": "2020-07-01"},
                {"employee_id": "E1003", "name": "Maria Lopez", "department": "hr", "role": "HR Business Partner", "salary_band": "L4", "start_date": "2018-11-20"},
                {"employee_id": "E1004", "name": "Sam Okonkwo", "department": "operations", "role": "SRE Lead", "salary_band": "L5", "start_date": "2017-05-15"},
            ]
        )
    write_meta(
        employees.with_suffix(".meta.json"),
        {"department": "hr", "clearance": "confidential", "title": "Employee Directory"},
    )

    revenue = struct_dir / "quarterly_revenue.csv"
    with revenue.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["quarter", "revenue_musd", "opex_musd", "ebitda_margin_pct"])
        w.writeheader()
        w.writerows(
            [
                {"quarter": "2024-Q4", "revenue_musd": 39.5, "opex_musd": 29.1, "ebitda_margin_pct": 16.8},
                {"quarter": "2025-Q1", "revenue_musd": 42.7, "opex_musd": 31.2, "ebitda_margin_pct": 18.4},
            ]
        )
    write_meta(
        revenue.with_suffix(".meta.json"),
        {"department": "finance", "clearance": "confidential", "title": "Quarterly Revenue"},
    )


def generate_logs() -> None:
    log_dir = DATA / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    events = [
        {
            "event_id": "AUD-9001",
            "timestamp": "2025-05-10T14:22:11Z",
            "severity": "WARNING",
            "service": "auth-gateway",
            "message": "Multiple failed login attempts for service account deploy-bot",
            "actor": "deploy-bot",
            "ip": "10.44.2.18",
        },
        {
            "event_id": "AUD-9002",
            "timestamp": "2025-05-11T03:05:44Z",
            "severity": "CRITICAL",
            "service": "api-gateway",
            "message": "P1 outage: upstream latency exceeded 5s threshold for /v2/payments",
            "actor": "system",
            "ip": "internal",
        },
        {
            "event_id": "AUD-9003",
            "timestamp": "2025-05-12T09:15:02Z",
            "severity": "INFO",
            "service": "rbac-audit",
            "message": "User u_guest denied access to finance_quarterly_memo_q1.pdf",
            "actor": "u_guest",
            "ip": "203.0.113.45",
        },
    ]
    audit_path = log_dir / "security_audit.json"
    audit_path.write_text(json.dumps(events, indent=2), encoding="utf-8")
    write_meta(
        audit_path.with_suffix(".meta.json"),
        {"department": "operations", "clearance": "confidential", "title": "Security Audit Trail"},
    )


def generate_compliance() -> None:
    comp_dir = DATA / "compliance"
    comp_dir.mkdir(parents=True, exist_ok=True)

    records = [
        {
            "record_id": "SOX-CTRL-014",
            "regulation": "SOX",
            "control_id": "AC-014",
            "status": "compliant",
            "summary": "Segregation of duties enforced for financial reporting systems.",
            "owner": "Elena Vogt",
            "last_review": "2025-04-01",
        },
        {
            "record_id": "GDPR-DSR-022",
            "regulation": "GDPR",
            "control_id": "DSR-022",
            "status": "in_remediation",
            "summary": "Data subject export automation pending for legacy CRM shard.",
            "owner": "Legal Ops",
            "last_review": "2025-05-01",
        },
    ]
    path = comp_dir / "regulatory_controls.json"
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    write_meta(
        path.with_suffix(".meta.json"),
        {"department": "compliance", "clearance": "restricted", "title": "Regulatory Controls Register"},
    )


def main() -> None:
    generate_pdfs()
    generate_csv()
    generate_logs()
    generate_compliance()
    print(f"Synthetic enterprise data written under {DATA}")


if __name__ == "__main__":
    main()
