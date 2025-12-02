"""
Flask Application Initialization
"""
from flask import Flask, render_template
import os
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask application
app = Flask(__name__)

# Configuration
app.config['UPLOAD_FOLDER'] = 'uploads/'
app.config['ALLOWED_EXTENSIONS'] = {'pdf', 'docx', 'txt', 'jpg', 'png'}
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')

# Create upload folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Error handler for file too large (413 error)
@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file size limit exceeded error"""
    logger.warning("File upload rejected: file too large")
    return render_template('result.html', 
                         error="File too large. Maximum size: 16MB"), 413

# Error handler for general bad requests (400 error)
@app.errorhandler(400)
def bad_request(error):
    """Handle bad request errors"""
    logger.warning(f"Bad request: {str(error)}")
    return render_template('result.html', 
                         error="Bad request. Please check your input."), 400

# Error handler for internal server errors (500 error)
@app.errorhandler(500)
def internal_server_error(error):
    """Handle internal server errors"""
    logger.error(f"Internal server error: {str(error)}", exc_info=True)
    return render_template('result.html', 
                         error="An internal error occurred. Please try again later."), 500

# Import routes after app initialization to avoid circular imports
from app import routes
