"""
Text extraction utilities for various document formats.
Supports PDF, DOCX, TXT, and image files (JPG, PNG).
"""

import logging
from typing import Optional

# Configure logging with full stack traces (Requirement 9.5)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def extract_text_from_pdf(file_path: str) -> str:
    """
    Extract text from PDF using PyPDF2.
    
    Args:
        file_path: Path to the PDF file
    
    Returns:
        Extracted text as string, empty string on failure
    """
    try:
        import PyPDF2
        
        text = ""
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        
        return text.strip()
    
    except Exception as e:
        logger.error(f"Failed to extract text from PDF {file_path}: {str(e)}", exc_info=True)
        return ""


def extract_text_from_docx(file_path: str) -> str:
    """
    Extract text from DOCX using python-docx.
    
    Args:
        file_path: Path to the DOCX file
    
    Returns:
        Extracted text as string, empty string on failure
    """
    try:
        from docx import Document
        
        doc = Document(file_path)
        text = ""
        
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        
        return text.strip()
    
    except Exception as e:
        logger.error(f"Failed to extract text from DOCX {file_path}: {str(e)}", exc_info=True)
        return ""


def extract_text_from_txt(file_path: str) -> str:
    """
    Extract text from TXT file.
    
    Args:
        file_path: Path to the TXT file
    
    Returns:
        Extracted text as string, empty string on failure
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            text = file.read()
        
        return text.strip()
    
    except UnicodeDecodeError:
        # Try with different encoding if UTF-8 fails
        try:
            with open(file_path, 'r', encoding='latin-1') as file:
                text = file.read()
            return text.strip()
        except Exception as e:
            logger.error(f"Failed to extract text from TXT {file_path}: {str(e)}", exc_info=True)
            return ""
    
    except Exception as e:
        logger.error(f"Failed to extract text from TXT {file_path}: {str(e)}", exc_info=True)
        return ""


def extract_text_from_image(file_path: str) -> str:
    """
    Extract text from image using Tesseract OCR.
    
    Args:
        file_path: Path to the image file (JPG or PNG)
    
    Returns:
        Extracted text as string, empty string on failure
    """
    try:
        import pytesseract
        from PIL import Image
        
        image = Image.open(file_path)
        text = pytesseract.image_to_string(image)
        
        return text.strip()
    
    except Exception as e:
        logger.error(f"Failed to extract text from image {file_path}: {str(e)}", exc_info=True)
        return ""


def extract_text(file_path: str, file_type: str) -> str:
    """
    Main extraction function that delegates to format-specific extractors.
    
    Args:
        file_path: Path to the uploaded file
        file_type: Detected file type ('pdf', 'docx', 'txt', 'jpg', 'png')
    
    Returns:
        Extracted text as string, empty string on failure
    """
    file_type = file_type.lower()
    
    if file_type == 'pdf':
        return extract_text_from_pdf(file_path)
    elif file_type == 'docx':
        return extract_text_from_docx(file_path)
    elif file_type == 'txt':
        return extract_text_from_txt(file_path)
    elif file_type in ['jpg', 'png', 'jpeg']:
        return extract_text_from_image(file_path)
    else:
        logger.warning(f"Unsupported file type: {file_type}")
        return ""
