#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pictures of the sheets of the T04 results workbook, printed by LibreOffice.

    python docs/manual/tools/workbook_images.py
"""
import subprocess
import tempfile
from pathlib import Path

import openpyxl
import openpyxl.styles
from PIL import Image, ImageChops

M = Path(__file__).resolve().parents[1]
SHEETS = {"Summary": 37, "Parameters": 3, "Statistics": 18, "Model": 26, "Uncertainty": 30, "Correlation": 12, "Diagnostics": 16, "Optimization": 40, "Run_Info": 28, "Exp_C": 20}

KEEP = {"Parameters": ["Parameter ID", "Parameter name", "Scale of refined value", "Initial value", "Refined value", "SE (refined scale)", "Linear value", "Relative SE of linear value (%)", "Status"]}
WIDTH = {"Parameters": 15, "Run_Info": 44, "Diagnostics": 30, "Model": 40}
COLUMNS = {"Model": 3}


def crop(im, margin=12):
    box = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
    return im.crop((max(box[0] - margin, 0), max(box[1] - margin, 0), min(box[2] + margin, im.width), min(box[3] + margin, im.height)))


with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    wb = openpyxl.load_workbook(M / "data/results/T04_result.xlsx")
    for name in wb.sheetnames:
        ws = wb[name]
        if name not in SHEETS:
            ws.sheet_state = "hidden"
            continue
        # the columns that a reader needs, wide enough to be read on paper; long texts take several lines
        head = {str(c.value): c.column_letter for c in ws[1] if c.value}
        for n, letter in head.items():
            if name in KEEP and n not in KEEP[name]:
                ws.column_dimensions[letter].hidden = True
        for row in ws.iter_rows(max_row=SHEETS[name]):
            for c in row:
                c.alignment = openpyxl.styles.Alignment(wrap_text=True, vertical="top")
        for dim in ws.column_dimensions.values():
            dim.width = min(dim.width or 12, WIDTH.get(name, 34))
        if name in ("Summary", "Model"):
            ws.column_dimensions["B"].width = 34
        for i in range(1, SHEETS[name] + 1):
            ws.row_dimensions[i].height = None
        ws.page_setup.orientation = "landscape"
        ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 1
        ws.sheet_properties.pageSetUpPr = openpyxl.worksheet.properties.PageSetupProperties(fitToPage=True)
        ws.print_area = f"A1:{openpyxl.utils.get_column_letter(min(ws.max_column, COLUMNS.get(name, 14)))}{min(ws.max_row, SHEETS[name])}"
        ws.print_options.gridLines = ws.print_options.headings = True
        ws.oddHeader.center.text = ws.oddFooter.center.text = ""
    wb.active = wb.sheetnames.index("Summary")
    wb.save(d / "b.xlsx")
    subprocess.run(["soffice", f"-env:UserInstallation=file://{d}/profile", "--headless", "--convert-to", "pdf", "--outdir", d, d / "b.xlsx"], check=True, capture_output=True, timeout=100)
    subprocess.run(["pdftoppm", "-r", "170", "-png", d / "b.pdf", d / "p"], check=True)
    pages = sorted(d.glob("p-*.png"))
    order = [n for n in wb.sheetnames if n in SHEETS]
    assert len(pages) == len(order), (len(pages), order)
    for name, p in zip(order, pages):
        crop(Image.open(p).convert("RGB")).quantize(64).save(M / f"images/gui/xlsx_{name}.png", optimize=True)
        print(name)
