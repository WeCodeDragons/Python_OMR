# Python GUI OMR Scanner

A desktop optical mark recognition application built with Python for scanning, reading, and validating filled OMR sheets. It combines OpenCV image processing, OCR support, CustomTkinter, and configurable JSON templates to provide an efficient graphical workflow for batch sheet processing.

## Screenshots

### Main window

![OMR Sheet Reader main window](main.png)

### Template designer

![OMR Sheet Reader template designer](temp.png)

## Features

- Scan one image or process an entire folder of OMR sheets
- Automatically align and perspective-correct scanned documents
- Create templates visually by drawing OMR, MCQ, printed serial, and barcode regions
- Auto-generate templates from a sample sheet
- Configure field validation, cross-field conditions, and row-level flags
- Export results as TXT, CSV, or JSON
- Review failed or flagged sheets separately
- Save and reload templates and validation rules
- Inspect detailed results for every scanned sheet

## Requirements

Install the required Python packages, including OpenCV, NumPy, Pillow, CustomTkinter, and the OCR backend you intend to use.

```bash
pip install opencv-python numpy pillow customtkinter easyocr
```

## Usage

On Windows, run:

```bash
run_omr_gui.bat
```

Or start the interface directly:

```bash
python omr_gui.py
```

Use the **Scan** tab to select an input folder or image, optional template and validation rules, threshold settings, and output format. Use the **Template Designer** tab to mark fields on an aligned sheet. Use **Validation & Conditions** to define validation requirements.

## Project Structure

- `omr_gui.py` — graphical application
- `omr_sheet_reader.py` — image processing and result extraction
- `omr_template_designer.py` — template design support
- `auto_omr_template_generator.py` — automatic region detection
- `*.json` — templates and validation rules
- `gndu/` — project-specific sheet samples and resources
