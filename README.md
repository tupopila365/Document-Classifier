# Document Classifier Web App

A Flask-based web application that automatically classifies documents into predefined categories using machine learning. Upload documents in various formats (PDF, DOCX, TXT, images) and get instant classification results with confidence scores.

## Overview

The Document Classifier extracts text from uploaded documents and uses a trained machine learning model (TF-IDF + Logistic Regression) to categorize them into one of five categories:

- **Invoice**: Bills, invoices, payment documents
- **Resume**: CVs, resumes, professional profiles
- **Letter**: Formal letters, correspondence
- **Report**: Business reports, analysis documents
- **Other**: Documents that don't fit the above categories

## Features

- 📄 Multi-format support: PDF, DOCX, TXT, JPG, PNG
- 🤖 Machine learning-based classification
- 📊 Confidence scores for predictions
- 🖼️ OCR support for image-based documents
- 🌐 Simple web interface
- ⚡ Fast processing and results

## Supported File Types

| Format | Extension | Processing Method |
|--------|-----------|-------------------|
| PDF | `.pdf` | PyPDF2 text extraction |
| Word Document | `.docx` | python-docx text extraction |
| Plain Text | `.txt` | Direct file reading |
| JPEG Image | `.jpg` | Tesseract OCR |
| PNG Image | `.png` | Tesseract OCR |

**Limitations:**
- Maximum file size: 16MB
- Image files require Tesseract OCR to be installed
- Password-protected PDFs are not supported
- Scanned PDFs require OCR (save as image first)

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Tesseract OCR (for image processing)

### Step 1: Install Python Dependencies

Clone the repository and navigate to the project directory:

```bash
cd Document-Classifier
```

Install required Python packages:

```bash
pip install -r requirements.txt
```

The `requirements.txt` includes:
- Flask (web framework)
- PyPDF2 (PDF text extraction)
- python-docx (DOCX text extraction)
- pytesseract (OCR wrapper)
- scikit-learn (machine learning)
- pytest (testing framework)
- hypothesis (property-based testing)

### Step 2: Install Tesseract OCR

Tesseract is required for extracting text from image files (JPG, PNG).

#### Ubuntu/Debian Linux

```bash
sudo apt-get update
sudo apt-get install tesseract-ocr
```

#### macOS

Using Homebrew:

```bash
brew install tesseract
```

#### Windows

1. Download the installer from the [Tesseract GitHub releases page](https://github.com/UB-Mannheim/tesseract/wiki)
2. Run the installer (e.g., `tesseract-ocr-w64-setup-v5.3.0.exe`)
3. Add Tesseract to your system PATH:
   - Default installation path: `C:\Program Files\Tesseract-OCR`
   - Add this path to your system's PATH environment variable

#### Verify Tesseract Installation

```bash
tesseract --version
```

You should see output showing the Tesseract version.

### Step 3: Train the Classification Model

Before running the application for the first time, you must train the machine learning model:

```bash
python ml/train_model.py
```

This command will:
- Create training data with example documents for each category
- Train a TF-IDF vectorizer and Logistic Regression classifier
- Save the trained models to `ml/models/classifier.pkl` and `ml/models/vectorizer.pkl`

You should see output confirming the model was trained and saved successfully.

## Running the Application

Start the Flask development server:

```bash
python run.py
```

The application will start on `http://localhost:5000`

You should see output similar to:
```
 * Running on http://0.0.0.0:5000
 * Debug mode: on
```

Open your web browser and navigate to `http://localhost:5000` to access the upload interface.

## Usage

1. **Access the Application**: Open `http://localhost:5000` in your web browser
2. **Upload a Document**: Click "Choose File" and select a document (PDF, DOCX, TXT, JPG, or PNG)
3. **Submit**: Click the upload/submit button
4. **View Results**: The application will display:
   - Original filename
   - Detected file type
   - Text preview (first 300 characters)
   - Predicted category
   - Confidence score (0-100%)

## Project Structure

```
Document-Classifier/
├── app/
│   ├── __init__.py           # Flask app initialization
│   ├── routes.py             # Web routes and request handlers
│   ├── templates/
│   │   ├── upload.html       # File upload form
│   │   └── result.html       # Classification results page
│   └── utils/
│       ├── detect_type.py    # File type detection
│       ├── extract_text.py   # Text extraction utilities
│       └── classify.py       # Document classifier
├── ml/
│   ├── train_model.py        # Model training script
│   └── models/
│       ├── classifier.pkl    # Trained classifier (generated)
│       └── vectorizer.pkl    # Trained vectorizer (generated)
├── uploads/                  # Temporary file storage
├── requirements.txt          # Python dependencies
├── run.py                    # Application entry point
└── README.md                 # This file
```

## Troubleshooting

### Issue: "Classification model not found"

**Error Message**: `Classification model not found. Please run the training script first`

**Solution**: Train the model before running the application:
```bash
python ml/train_model.py
```

### Issue: Tesseract not found when processing images

**Error Message**: `TesseractNotFoundError` or `Failed to extract text from image`

**Solution**: 
1. Verify Tesseract is installed: `tesseract --version`
2. On Windows, ensure Tesseract is in your PATH
3. Alternatively, set the Tesseract path in your code:
   ```python
   import pytesseract
   pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
   ```

### Issue: "No text could be extracted from the document"

**Possible Causes**:
- PDF is password-protected
- PDF contains only images (scanned document)
- Image quality is too poor for OCR
- Document is empty or corrupted

**Solutions**:
- For scanned PDFs: Convert to image format (JPG/PNG) first
- For password-protected PDFs: Remove password protection
- For poor quality images: Enhance image quality before uploading
- Verify the document contains actual text content

### Issue: Import errors or missing modules

**Error Message**: `ModuleNotFoundError: No module named 'flask'` (or similar)

**Solution**: Install all dependencies:
```bash
pip install -r requirements.txt
```

### Issue: Port 5000 already in use

**Error Message**: `Address already in use` or `Port 5000 is in use`

**Solution**: 
1. Stop the process using port 5000
2. Or modify `run.py` to use a different port:
   ```python
   app.run(debug=True, host='0.0.0.0', port=5001)
   ```

### Issue: File upload fails or returns error

**Possible Causes**:
- File exceeds 16MB size limit
- Unsupported file type
- File is corrupted

**Solutions**:
- Check file size (must be under 16MB)
- Verify file extension is one of: pdf, docx, txt, jpg, png
- Try a different file to rule out corruption

### Issue: Low confidence scores or incorrect classifications

**Possible Causes**:
- Document content is ambiguous
- Training data doesn't cover the document type well
- Extracted text is incomplete or poor quality

**Solutions**:
- Review the text preview to ensure extraction worked correctly
- Consider retraining the model with more diverse examples
- For images, ensure OCR quality is good (clear, high-resolution images)

## Development

### Running Tests

Run the test suite:

```bash
pytest
```

Run with coverage:

```bash
pytest --cov=app --cov=ml
```

### Retraining the Model

To improve classification accuracy, you can modify the training data in `ml/train_model.py` and retrain:

```bash
python ml/train_model.py
```

Add more diverse examples for each category to improve model performance.

## Technical Details

- **Web Framework**: Flask 2.3+
- **Machine Learning**: scikit-learn (TF-IDF + Logistic Regression)
- **PDF Processing**: PyPDF2
- **DOCX Processing**: python-docx
- **OCR Engine**: Tesseract via pytesseract
- **Testing**: pytest, Hypothesis

## License

This project is provided as-is for educational and commercial use.

## Support

For issues, questions, or contributions, please refer to the project repository or contact the development team.
