import os
import sys
from pathlib import Path

def convert_docx_to_pdf():
    docx_file = Path(r"c:\Users\ASUS\OneDrive\Desktop\stockpred\research\paper\manuscript.docx")
    pdf_file = Path(r"c:\Users\ASUS\OneDrive\Desktop\stockpred\research\paper\manuscript.pdf")
    
    try:
        import win32com.client
        word = win32com.client.Dispatch("Word.Application")
        word.Visible = False
        doc = word.Documents.Open(str(docx_file))
        # 17 = wdFormatPDF
        doc.SaveAs(str(pdf_file), FileFormat=17)
        doc.Close()
        word.Quit()
        print(f"[SUCCESS] PDF created at {pdf_file}")
    except Exception as e:
        print(f"[NOTICE] COM conversion not available: {e}")

if __name__ == '__main__':
    convert_docx_to_pdf()
