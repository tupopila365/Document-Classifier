"""
File type detection utility for the Document Classifier.

This module provides functionality to identify file formats based on file extensions.
Supports: PDF, DOCX, TXT, JPG, PNG
"""

import os


def detect_file_type(filename: str, file_content: bytes = None) -> str:
    """
    Detect file type from filename extension.
    
    Args:
        filename: Original filename with extension
        file_content: Binary content of the file (optional, for future validation)
    
    Returns:
        File type as string: 'pdf', 'docx', 'txt', 'jpg', 'png', or 'unknown'
    
    Requirements: 2.1, 2.2, 2.3, 2.4
    """
    if not filename:
        return 'unknown'
    
    # Extract the file extension and normalize to lowercase
    _, ext = os.path.splitext(filename)
    ext = ext.lower().lstrip('.')
    
    # Map of supported file extensions
    supported_types = {
        'pdf': 'pdf',
        'docx': 'docx',
        'txt': 'txt',
        'jpg': 'jpg',
        'jpeg': 'jpg',  # Treat jpeg as jpg
        'png': 'png'
    }
    
    return supported_types.get(ext, 'unknown')
