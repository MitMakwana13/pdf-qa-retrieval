"""Write a small, original demo PDF (a fictional club handbook) for trying the app.

    python scripts/make_sample_pdf.py            # docs/sample_handbook.pdf (text PDF)
    python scripts/make_sample_pdf.py --scanned  # docs/sample_handbook_scanned.pdf (images only)

The --scanned variant rasterises every page, so it has no text layer. It exists
to demonstrate the failure case described in the README.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pymupdf

OUT_DIR = Path(__file__).resolve().parent.parent / "docs"

PAGES: list[tuple[str, list[str]]] = [
    (
        "Riverside Cycling Club: Member Handbook",
        [
            "Riverside Cycling Club is a volunteer-run club founded in 2011. The club "
            "organises group rides, maintenance workshops and an annual charity event.",
            "Group rides leave from the Old Mill car park every Saturday at 8:00 AM. "
            "Riders must arrive ten minutes early for the safety briefing. Rides are "
            "cancelled if the forecast shows lightning or wind gusts above 60 km/h.",
            "Helmets are mandatory on every club ride. Rear lights are required for any "
            "ride that starts before sunrise or ends after sunset.",
        ],
    ),
    (
        "Membership and Refunds",
        [
            "Membership runs from 1 April to 31 March. New members who join after "
            "1 October pay half of the annual fee for the remainder of that season.",
            "Members may cancel within 14 days of joining and receive a full refund. "
            "After 14 days, fees are not refundable, but a membership can be transferred "
            "to another person once per season by emailing the membership secretary.",
        ],
    ),
    (
        "Fees",
        [
            "The table below lists the annual fee and the number of guest passes for each membership tier.",
        ],
    ),
    (
        "Equipment Library and Conduct",
        [
            "Members can borrow tools from the equipment library for up to seven days. "
            "Late returns incur a fee of 2 euros per day. Lost tools must be replaced "
            "at the member's expense.",
            "The club follows a no-drop policy on beginner rides: the group waits for "
            "the slowest rider at every junction. Disputes are handled by the welfare "
            "officer, whose decision can be appealed to the committee within 30 days.",
        ],
    ),
]

FEE_TABLE = [
    ("Tier", "Annual fee", "Guest passes"),
    ("Junior", "20 euros", "1"),
    ("Adult", "45 euros", "3"),
    ("Family", "90 euros", "6"),
]


def build_text_pdf() -> pymupdf.Document:
    doc = pymupdf.open()
    for number, (title, paragraphs) in enumerate(PAGES, start=1):
        page = doc.new_page()  # A4-ish default size
        page.insert_text((72, 80), title, fontsize=16, fontname="helv")
        y = 110
        for para in paragraphs:
            rect = pymupdf.Rect(72, y, 523, y + 120)
            page.insert_textbox(rect, para, fontsize=11, fontname="helv")
            y += 90
        if title == "Fees":
            # A real grid: each cell is placed separately, as in many PDFs.
            for row, cells in enumerate(FEE_TABLE):
                for col, cell in enumerate(cells):
                    page.insert_text((72 + col * 150, y + row * 22), cell, fontsize=11)
        page.insert_text((290, 800), str(number), fontsize=9)
    return doc


def rasterise(doc: pymupdf.Document) -> pymupdf.Document:
    scanned = pymupdf.open()
    for page in doc:
        pix = page.get_pixmap(dpi=100, colorspace=pymupdf.csGRAY)
        new_page = scanned.new_page(width=page.rect.width, height=page.rect.height)
        new_page.insert_image(new_page.rect, stream=pix.tobytes("jpeg"))
    return scanned


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scanned", action="store_true", help="write an image-only copy")
    args = parser.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    doc = build_text_pdf()
    if args.scanned:
        doc = rasterise(doc)
        out = OUT_DIR / "sample_handbook_scanned.pdf"
    else:
        out = OUT_DIR / "sample_handbook.pdf"
    doc.save(out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
