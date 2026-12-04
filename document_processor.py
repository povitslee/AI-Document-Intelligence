from pypdf import PdfReader
from docx import Document

def extract_text(file):
    filename = file.name.lower()
    if filename.endswith('.pdf'):
        reader = PdfReader(file)
        text = ''
        for page in reader.pages:
            text += page.extract_text() or ''
        return text
    
    elif filename.endswith('.docx'):
        document = Document(file)
        text = ''

        for paragraph in document.paragraphs:
            text += paragraph.text or ''
        return text

    else:
        raise ValueError("Unsupported file format. Please provide a PDF or DOCX file.")
        
    