"""
Field-level evaluation of OCR + structured extraction.

Generates synthetic German and English invoices with known values,
saves each one twice (a digital PDF and a degraded "scan" image),
runs them through app.ocr + app.extraction and reports, per field,
how often the true value was found, plus phone false positives.

Run from the repo root:
    python scripts/evaluate_extraction.py              # 20 invoices
    python scripts/evaluate_extraction.py --n 40
    python scripts/evaluate_extraction.py --real data/labels.json

--real takes a JSON list of {"file": "...", "fields": {"dates": "...", ...}}
so the same scoring can be run on hand-labelled real documents.
"""

import argparse
import json
import random
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image, ImageFilter
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from app.ocr import extract_text
from app.extraction import extract_structured_data

FIELDS = ["dates", "amounts", "ibans", "emails", "phones", "reference_numbers"]


def _de_amount(x: float) -> str:
    s = f"{x:,.2f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def _iban(rng: random.Random) -> str:
    """A German IBAN with a correct mod-97 check number."""
    bban = "".join(str(rng.randint(0, 9)) for _ in range(18))
    check = 98 - int(bban + "131400") % 97  # "DE00" -> D=13, E=14
    raw = f"DE{check:02d}{bban}"
    return " ".join(raw[i:i + 4] for i in range(0, len(raw), 4))


def make_invoice(i: int, rng: random.Random) -> dict:
    german = i % 2 == 0
    day, month, year = rng.randint(1, 28), rng.randint(1, 12), rng.choice([2024, 2025])
    net = round(rng.uniform(80, 9000), 2)
    vat = round(net * 0.19, 2)
    total = round(net + vat, 2)
    inv_no = f"RE-{year}-{rng.randint(1000, 99999)}"
    iban = _iban(rng)
    phone = f"0{rng.randint(30, 999)} {rng.randint(100, 999)} {rng.randint(1000, 9999)}"
    email = f"buchhaltung{i}@lieferant-{rng.randint(1, 99)}.de"

    if german:
        date = f"{day:02d}.{month:02d}.{year}"
        amount = _de_amount(total)
        lines = [
            "Muster Lieferant GmbH",
            "Industriestraße 12, 94342 Straßkirchen",
            f"Telefon: {phone}",
            f"E-Mail: {email}",
            "",
            "RECHNUNG",
            f"Rechnungsnummer: {inv_no}",
            f"Rechnungsdatum: {date}",
            "",
            "Pos.  Beschreibung                      Menge",
            f"1     Schraubfundament M8, verzinkt     {rng.randint(10, 400)}",
            f"2     Montagematerial                   {rng.randint(1, 40)}",
            "",
            f"Nettobetrag: {_de_amount(net)} EUR",
            f"MwSt. 19%: {_de_amount(vat)} EUR",
            f"Gesamtbetrag: {amount} EUR",
            "",
            "Bitte überweisen Sie den Betrag innerhalb von 14 Tagen.",
            f"IBAN: {iban}",
            "BIC: GENODEF1XXX",
        ]
    else:
        date = f"{year}-{month:02d}-{day:02d}"
        amount = f"{total:,.2f}"
        lines = [
            "Sample Supplier Ltd.",
            "12 Industrial Road, Straubing",
            f"Phone: {phone}",
            f"Email: {email}",
            "",
            "INVOICE",
            f"Invoice No: {inv_no}",
            f"Invoice date: {date}",
            "",
            "Item  Description                       Qty",
            f"1     Ground screw M8, galvanised       {rng.randint(10, 400)}",
            f"2     Mounting kit                      {rng.randint(1, 40)}",
            "",
            f"Net amount: EUR {net:,.2f}",
            f"VAT 19%: EUR {vat:,.2f}",
            f"Total: EUR {amount}",
            "",
            "Please pay within 14 days.",
            f"IBAN: {iban}",
        ]
    truth = {
        "dates": date,
        "amounts": amount,
        "ibans": iban,
        "emails": email,
        "phones": phone,
        "reference_numbers": inv_no,
    }
    return {"lines": lines, "truth": truth, "lang": "de" if german else "en"}


def write_pdf(lines: list[str], path: Path) -> None:
    c = canvas.Canvas(str(path), pagesize=A4)
    y = A4[1] - 60
    for line in lines:
        c.setFont("Helvetica-Bold" if line.isupper() and line else "Helvetica", 11)
        c.drawString(50, y, line)
        y -= 18
    c.save()


def write_scan(pdf_path: Path, img_path: Path, rng: random.Random) -> None:
    """Rasterise at 150 dpi, tilt slightly, blur, add noise: a cheap office scan."""
    from pdf2image import convert_from_path

    img = convert_from_path(str(pdf_path), dpi=150)[0].convert("L")
    img = img.rotate(rng.uniform(-1.5, 1.5), expand=True, fillcolor=255)
    img = img.filter(ImageFilter.GaussianBlur(0.6))
    px = img.load()
    w, h = img.size
    for _ in range(w * h // 60):
        x, y = rng.randrange(w), rng.randrange(h)
        px[x, y] = rng.choice([0, 255])
    img.save(img_path)


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s).lower()


def score(extracted: dict, truth: dict) -> dict:
    out = {}
    for f, true_val in truth.items():
        found = [_norm(v) for v in extracted.get(f, [])]
        out[f] = _norm(true_val) in found
    out["iban_flagged"] = bool(extracted.get("needs_review"))
    out["iban_wrong"] = bool(extracted.get("ibans")) and not out.get("ibans", True)
    out["phone_false_positives"] = sum(
        1 for p in extracted.get("phones", []) if _norm(p) != _norm(truth.get("phones", "#"))
    )
    return out


def report(name: str, rows: list[dict]) -> dict:
    n = len(rows)
    summary = {f: sum(r[f] for r in rows if f in r) for f in FIELDS}
    fp = sum(r["phone_false_positives"] for r in rows)
    correct = sum(summary.values())
    total = sum(1 for r in rows for f in FIELDS if f in r)
    print(f"\n{name}  ({n} documents)")
    for f in FIELDS:
        print(f"  {f:<18} {summary[f]:>3}/{n}")
    print(f"  {'all fields':<18} {correct:>3}/{total}  ({100 * correct / total:.0f}%)")
    wrong = sum(r.get("iban_wrong", False) for r in rows)
    caught = sum(r.get("iban_wrong", False) and r.get("iban_flagged", False) for r in rows)
    print(f"  phone false positives: {fp}")
    print(f"  misread IBANs caught by checksum: {caught}/{wrong}")
    return {"n": n, "per_field": summary, "correct": correct, "total": total,
            "phone_fp": fp, "iban_wrong": wrong, "iban_caught": caught}


def run_synthetic(n: int, seed: int) -> dict:
    rng = random.Random(seed)
    results = {"digital_pdf": [], "scanned_image": []}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for i in range(n):
            inv = make_invoice(i, rng)
            pdf = tmp / f"inv_{i}.pdf"
            png = tmp / f"inv_{i}.png"
            write_pdf(inv["lines"], pdf)
            write_scan(pdf, png, rng)
            for kind, path in (("digital_pdf", pdf), ("scanned_image", png)):
                text = extract_text(path)["text"]
                results[kind].append(score(extract_structured_data(text), inv["truth"]))
    return {k: report(k, v) for k, v in results.items()}


def run_real(labels_path: Path) -> dict:
    labels = json.loads(labels_path.read_text())
    rows = []
    for item in labels:
        text = extract_text(labels_path.parent / item["file"])["text"]
        rows.append(score(extract_structured_data(text), item["fields"]))
    return {"real": report("real documents", rows)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--real", type=Path)
    ap.add_argument("--json", type=Path, help="write the summary to this file")
    args = ap.parse_args()
    summary = run_real(args.real) if args.real else run_synthetic(args.n, args.seed)
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2))
