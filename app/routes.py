"""
Flask Routes for Document Classifier Web Application

This module handles HTTP requests for document upload and classification.
Requirements: 1.1, 1.2, 1.4, 1.5, 2.5, 4.1, 4.2, 6.1, 6.2, 6.3, 6.4, 6.5, 6.6
"""

import os
import logging
from flask import render_template, request, flash
from werkzeug.utils import secure_filename
from app import app
from app.utils.detect_type import detect_file_type
from app.utils.extract_text import extract_text
from app.utils.classify import DocumentClassifier

# Configure logging with full stack traces (Requirement 9.5)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('app.log')
    ]
)
logger = logging.getLogger(__name__)

# Initialize classifier (load models once at startup)
try:
    classifier = DocumentClassifier(
        model_path='ml/models/classifier.pkl',
        vectorizer_path='ml/models/vectorizer.pkl'
    )
    logger.info("Classification models loaded successfully")
except Exception as e:
    logger.error(f"Failed to load classification models: {str(e)}")
    classifier = None


@app.route('/', methods=['GET'])
def upload_form():
    """
    Render the upload form page.
    
    Requirements: 1.1
    
    Returns:
        Rendered upload.html template
    """
    return render_template('upload.html')


@app.route('/classify', methods=['POST'])
def classify_document():
    """
    Process uploaded file and return classification results.
    
    This route handles:
    - File validation
    - File type detection
    - Text extraction
    - Document classification
    - Result rendering
    - Temporary file cleanup
    
    Requirements: 1.2, 1.4, 1.5, 2.5, 4.1, 4.2, 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 9.1, 9.2, 9.3, 9.4, 9.5
    
    Returns:
        Rendered result.html template with classification data or error message
    """
    temp_file_path = None
    
    try:
        # Validate file is present in request (Requirement 1.4, 9.1)
        if 'file' not in request.files:
            logger.warning("No file part in request")
            return render_template('result.html', 
                                 error="No file selected. Please choose a file to upload."), 400
        
        file = request.files['file']
        
        # Validate file was actually selected (Requirement 1.4, 9.1)
        if file.filename == '':
            logger.warning("Empty filename in request")
            return render_template('result.html',
                                 error="No file selected. Please choose a file to upload."), 400
        
        # Get original filename
        filename = secure_filename(file.filename)
        
        # Validate filename is not empty after sanitization
        if not filename:
            logger.warning("Invalid filename after sanitization")
            return render_template('result.html',
                                 error="Invalid filename. Please use a valid file name."), 400
        
        # Save uploaded file to temporary location (Requirement 1.5)
        try:
            temp_file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(temp_file_path)
            logger.info(f"File saved to temporary location: {temp_file_path}")
        except Exception as e:
            logger.error(f"Failed to save uploaded file: {str(e)}", exc_info=True)
            return render_template('result.html',
                                 error="Failed to save uploaded file. Please try again."), 500
        
        # Detect file type using detect_type utility (Requirement 2.5)
        file_type = detect_file_type(filename)
        logger.info(f"Detected file type: {file_type}")
        
        # Validate file type is supported (Requirement 2.5, 9.4)
        if file_type == 'unknown' or file_type not in app.config['ALLOWED_EXTENSIONS']:
            logger.warning(f"Unsupported file type: {file_type}")
            return render_template('result.html',
                                 error="Unsupported file type. Supported types: PDF, DOCX, TXT, JPG, PNG"), 400
        
        # Extract text using extract_text utility (Requirement 9.2)
        try:
            extracted_text = extract_text(temp_file_path, file_type)
            logger.info(f"Extracted text length: {len(extracted_text)} characters")
        except Exception as e:
            logger.error(f"Text extraction failed: {str(e)}", exc_info=True)
            # Provide format-specific error messages
            if file_type == 'pdf':
                error_msg = "Failed to extract text from PDF. File may be corrupted or password-protected."
            elif file_type == 'docx':
                error_msg = "Failed to extract text from DOCX. File may be corrupted."
            elif file_type in ['jpg', 'png', 'jpeg']:
                error_msg = "Failed to extract text from image. Ensure Tesseract is installed and image contains readable text."
            else:
                error_msg = "Failed to extract text from file. Please check the file format."
            return render_template('result.html', error=error_msg), 500
        
        # Handle case where no text was extracted (Requirement 9.2)
        if not extracted_text or not extracted_text.strip():
            logger.warning("No text could be extracted from document")
            return render_template('result.html',
                                 error="No text could be extracted from the document. Classification may be inaccurate."), 400
        
        # Check if classifier is available (Requirement 9.3)
        if classifier is None:
            logger.error("Classifier not initialized - models not loaded")
            return render_template('result.html',
                                 error="Classification model not found. Please run the training script first: python ml/train_model.py"), 500
        
        # Classify document using DocumentClassifier (Requirements 4.1, 4.2, 9.5)
        try:
            predicted_category, confidence = classifier.predict(extracted_text)
            logger.info(f"Classification: {predicted_category} (confidence: {confidence:.2f}%)")
        except Exception as e:
            logger.error(f"Classification failed: {str(e)}", exc_info=True)
            return render_template('result.html',
                                 error="Classification failed. Please try again or contact support."), 500
        
        # Prepare result data (Requirements 6.1, 6.2, 6.3, 6.4, 6.5, 6.6)
        result_data = {
            'filename': filename,                    # Requirement 6.1
            'file_type': file_type,                  # Requirement 6.2
            'extracted_text': extracted_text,        # Requirement 6.3 (preview handled in template)
            'predicted_category': predicted_category, # Requirement 6.4
            'confidence': confidence                  # Requirements 6.5, 6.6 (formatting in template)
        }
        
        # Render result template with classification data
        return render_template('result.html', **result_data)
    
    except Exception as e:
        # Handle unexpected errors (Requirement 9.5)
        logger.error(f"Unexpected error during classification: {str(e)}", exc_info=True)
        return render_template('result.html',
                             error="An unexpected error occurred. Please try again."), 500
    
    finally:
        # Clean up temporary files after processing (including on errors)
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.remove(temp_file_path)
                logger.info(f"Cleaned up temporary file: {temp_file_path}")
            except Exception as e:
                logger.error(f"Failed to clean up temporary file {temp_file_path}: {str(e)}", exc_info=True)
