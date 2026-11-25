"""OCR: PNG and PDF documents in, structured text out.

Stateless like the rest of this service: a document is written to a private working
directory for the length of one request and removed after it, and what was read is returned
and kept nowhere. Heavy dependencies - PDFium, OpenCV, Pillow, the Tesseract executable - are
imported or started only when a request needs them, so a Face or Speech runtime never loads
any of them and an OCR runtime never loads a Face or Speech model.
"""
