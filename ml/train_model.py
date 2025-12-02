"""
Machine Learning Model Training Script
Trains a document classifier using TF-IDF vectorization and Logistic Regression
"""

import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def prepare_training_data():
    """
    Prepare training samples for all five categories
    
    Returns:
        Tuple of (texts, labels) where texts is a list of training text samples
        and labels is a list of corresponding category labels
    """
    texts = []
    labels = []
    
    # Invoice samples (10 examples)
    invoice_samples = [
        "INVOICE #12345 Date: 01/15/2024 Bill To: ABC Company Amount Due: $1,500.00 Payment Terms: Net 30 Invoice Total: $1,500.00 Please remit payment to the address below.",
        "Invoice Number: INV-2024-001 Invoice Date: January 20, 2024 Due Date: February 20, 2024 Bill To: XYZ Corporation Items: Consulting Services $2,000.00 Subtotal: $2,000.00 Tax: $160.00 Total Amount Due: $2,160.00",
        "TAX INVOICE Invoice No: 98765 Date: 03/10/2024 Customer: Tech Solutions Ltd Payment Terms: Due on Receipt Line Items: Software License $500.00 Support Services $300.00 Total: $800.00",
        "COMMERCIAL INVOICE Seller: Global Exports Invoice #: CE-2024-456 Date: 02/28/2024 Buyer: Import Co Amount: $5,000.00 Payment Method: Wire Transfer Invoice Total: $5,000.00",
        "Invoice Statement Account Number: 123456 Statement Date: 04/01/2024 Amount Due: $750.00 Due Date: 04/30/2024 Previous Balance: $0.00 New Charges: $750.00 Please pay by due date.",
        "BILLING INVOICE Invoice ID: BIL-789 Billing Period: March 2024 Customer: Enterprise Inc Services Rendered: $3,200.00 Total Amount Due: $3,200.00 Payment Terms: Net 15",
        "Invoice for Professional Services Invoice Number: PS-2024-12 Date: 05/15/2024 Client: ABC Ltd Description: Consulting Hours Amount: $4,500.00 Total Due: $4,500.00",
        "PURCHASE INVOICE PO Number: PO-5678 Invoice Date: 06/01/2024 Vendor: Supply Co Items Purchased: Office Supplies Invoice Amount: $1,200.00 Payment Due: 06/30/2024",
        "Service Invoice Invoice #: SRV-2024-99 Date of Service: 07/10/2024 Customer Name: John Doe Services: Maintenance $600.00 Total Amount: $600.00 Please remit payment promptly.",
        "FINAL INVOICE Project: Website Development Invoice Number: FIN-2024-33 Date: 08/20/2024 Client: Digital Agency Total Project Cost: $10,000.00 Amount Due: $10,000.00 Payment Terms: Due upon receipt"
    ]
    
    # Resume samples (10 examples)
    resume_samples = [
        "RESUME John Smith Email: john.smith@email.com Phone: (555) 123-4567 OBJECTIVE: Seeking software engineer position EXPERIENCE: Senior Developer at Tech Corp 2020-2024 EDUCATION: BS Computer Science, State University 2016 SKILLS: Python, Java, JavaScript",
        "Curriculum Vitae Jane Doe Contact: jane.doe@email.com PROFESSIONAL SUMMARY: Experienced marketing manager with 10 years experience WORK HISTORY: Marketing Manager, ABC Company 2018-Present EDUCATION: MBA Marketing, Business School 2015 SKILLS: Digital Marketing, SEO, Analytics",
        "PROFESSIONAL RESUME Michael Johnson Address: 123 Main St Phone: 555-987-6543 CAREER OBJECTIVE: Project management role EXPERIENCE: Project Manager at Global Inc 2019-2024 Led teams of 15+ people EDUCATION: PMP Certified SKILLS: Agile, Scrum, Leadership",
        "Resume Sarah Williams Email: sarah.w@email.com SUMMARY: Data scientist with expertise in machine learning PROFESSIONAL EXPERIENCE: Data Scientist, Analytics Co 2021-Present EDUCATION: MS Data Science 2020 TECHNICAL SKILLS: Python, R, TensorFlow, SQL",
        "CV - Robert Brown Contact Information: robert.brown@email.com OBJECTIVE: Senior accountant position WORK EXPERIENCE: Accountant at Finance Corp 2017-2024 EDUCATION: CPA, BS Accounting 2016 SKILLS: Financial reporting, Tax preparation, QuickBooks",
        "RESUME Emily Davis Phone: (555) 246-8135 Email: emily.davis@email.com PROFESSIONAL GOAL: Human resources manager EXPERIENCE: HR Specialist, People Co 2019-2024 EDUCATION: BA Human Resources 2018 SKILLS: Recruitment, Employee relations, HRIS",
        "Professional Resume David Martinez Contact: david.m@email.com CAREER SUMMARY: Mechanical engineer with 8 years experience EMPLOYMENT: Senior Engineer, Manufacturing Inc 2016-2024 EDUCATION: BS Mechanical Engineering 2015 SKILLS: CAD, SolidWorks, Project management",
        "CURRICULUM VITAE Lisa Anderson Email: lisa.anderson@email.com OBJECTIVE: Teaching position in higher education ACADEMIC EXPERIENCE: Assistant Professor 2020-Present EDUCATION: PhD Education 2019 PUBLICATIONS: 5 peer-reviewed articles SKILLS: Curriculum development, Research",
        "Resume - James Wilson Contact: james.wilson@email.com Phone: 555-369-2580 SUMMARY: Sales professional with proven track record SALES EXPERIENCE: Account Executive, Sales Corp 2018-2024 Exceeded quota by 150% EDUCATION: BA Business 2017 SKILLS: Negotiation, CRM, Presentations",
        "PROFESSIONAL CV Jennifer Taylor Email: jennifer.taylor@email.com OBJECTIVE: Graphic designer position EXPERIENCE: Senior Designer at Creative Agency 2019-2024 EDUCATION: BFA Graphic Design 2018 PORTFOLIO: Available upon request SKILLS: Adobe Creative Suite, UI/UX, Branding"
    ]
    
    # Letter samples (10 examples)
    letter_samples = [
        "Dear Mr. Johnson, I am writing to express my sincere gratitude for your assistance with the recent project. Your expertise and dedication were invaluable. Thank you again for your support. Sincerely, Mary Smith",
        "Dear Hiring Manager, I am writing to apply for the Marketing Coordinator position advertised on your website. With my background in digital marketing and three years of experience, I believe I would be an excellent fit. I look forward to hearing from you. Best regards, Tom Anderson",
        "Dear Dr. Williams, Thank you for taking the time to meet with me yesterday. I appreciated learning more about your research program. Please let me know if you need any additional information. Yours truly, Sarah Chen",
        "Dear Customer, We are pleased to inform you that your order has been processed and will ship within 2-3 business days. Thank you for your patience. If you have any questions, please contact our support team. Kind regards, Customer Service Team",
        "Dear Board Members, I am writing to formally submit my resignation from the board effective March 31st. It has been an honor to serve. I wish the organization continued success. Respectfully, Michael Roberts",
        "Dear Professor Davis, I am writing to request a letter of recommendation for my graduate school application. I greatly enjoyed your course and would be honored if you could support my application. Thank you for your consideration. Sincerely, Emily White",
        "Dear Valued Client, We wanted to reach out to inform you of some exciting changes to our service offerings. We believe these enhancements will provide even greater value. Please don't hesitate to contact us with questions. Warm regards, Account Management Team",
        "Dear Sir or Madam, I am writing to inquire about the availability of conference rooms for a corporate event in June. Could you please provide information about capacity and pricing? I look forward to your response. Yours faithfully, David Lee",
        "Dear Neighbor, I hope this letter finds you well. I wanted to inform you that we will be doing some construction work next week. We apologize for any inconvenience. Please feel free to contact me if you have concerns. Best wishes, Jennifer Martinez",
        "Dear Scholarship Committee, I am writing to apply for the Academic Excellence Scholarship. As a dedicated student with a 4.0 GPA, I believe I meet your criteria. Thank you for considering my application. Respectfully yours, Christopher Brown"
    ]
    
    # Report samples (10 examples)
    report_samples = [
        "QUARTERLY FINANCIAL REPORT Executive Summary: This report presents the financial performance for Q1 2024. Key Findings: Revenue increased 15% year-over-year. Analysis: Strong growth in core business segments. Recommendations: Continue investment in growth initiatives. Conclusion: Positive outlook for remainder of year.",
        "ANNUAL PERFORMANCE REPORT Introduction: This document summarizes organizational performance for 2023. Methodology: Data collected from all departments. Results: 95% of objectives met or exceeded. Discussion: Success attributed to strong leadership and employee engagement. Recommendations: Maintain current strategies with minor adjustments.",
        "MARKET RESEARCH REPORT Executive Summary: Analysis of consumer trends in technology sector. Findings: Mobile usage continues to dominate. Market size estimated at $500B. Analysis: Significant opportunities in emerging markets. Recommendations: Focus on mobile-first strategy. Conclusion: Market conditions favorable for expansion.",
        "PROJECT STATUS REPORT Project Name: Website Redesign Reporting Period: March 2024 Progress: 75% complete, on schedule. Key Accomplishments: Design phase completed. Challenges: Minor delays in content migration. Next Steps: Begin user testing phase. Conclusion: Project tracking well against timeline.",
        "ENVIRONMENTAL IMPACT REPORT Study Area: Downtown Development Project Executive Summary: Assessment of environmental effects. Findings: Minimal impact on local ecosystem. Analysis: Mitigation measures adequate. Recommendations: Proceed with proposed safeguards. Conclusion: Project environmentally sustainable.",
        "TECHNICAL ANALYSIS REPORT System: Cloud Infrastructure Performance Report Period: February 2024 Findings: 99.9% uptime achieved. Analysis: System performing above benchmarks. Issues: Two minor outages resolved quickly. Recommendations: Increase redundancy in backup systems. Summary: Overall excellent performance.",
        "INCIDENT INVESTIGATION REPORT Incident Date: January 15, 2024 Summary: Power outage affecting Building A. Root Cause Analysis: Equipment failure in main transformer. Findings: Maintenance schedule inadequate. Recommendations: Implement quarterly inspections. Conclusion: Preventable incident, corrective actions identified.",
        "SALES PERFORMANCE REPORT Quarter: Q4 2023 Executive Summary: Record sales achieved. Key Metrics: 25% growth over previous quarter. Analysis: New product line exceeded expectations. Regional Performance: All regions showed growth. Recommendations: Expand successful strategies. Conclusion: Strong finish to fiscal year.",
        "RESEARCH FINDINGS REPORT Study Title: Consumer Behavior in E-commerce Abstract: Investigation of online shopping patterns. Methodology: Survey of 1000 participants. Results: Mobile shopping increased 40%. Discussion: Implications for retail strategy. Recommendations: Optimize mobile experience. Conclusion: Clear shift toward mobile commerce.",
        "AUDIT REPORT Organization: ABC Corporation Audit Period: Fiscal Year 2023 Scope: Financial statements and internal controls. Findings: Generally compliant with regulations. Exceptions: Three minor control weaknesses identified. Recommendations: Strengthen documentation procedures. Opinion: Unqualified opinion issued. Conclusion: Financial statements fairly presented."
    ]
    
    # Other samples (10 examples)
    other_samples = [
        "Recipe for Chocolate Chip Cookies Ingredients: 2 cups flour, 1 cup sugar, 1 cup butter, 2 eggs, 1 tsp vanilla, 2 cups chocolate chips. Instructions: Preheat oven to 350F. Mix ingredients. Bake for 12 minutes. Enjoy!",
        "Movie Review: The latest blockbuster was entertaining but predictable. The special effects were impressive, and the acting was solid. Overall rating: 3.5 out of 5 stars. Worth watching for action fans.",
        "Travel Blog Post: My trip to Paris was amazing! The Eiffel Tower was breathtaking, and the food was incredible. I spent three days exploring museums and cafes. Can't wait to return someday.",
        "Product Description: Premium Wireless Headphones - Features: Noise cancellation, 30-hour battery life, Bluetooth 5.0, comfortable ear cushions. Perfect for music lovers and travelers. Available in black, white, and blue.",
        "Social Media Post: Just finished an amazing workout at the gym! Feeling energized and ready to tackle the day. Remember to stay hydrated and keep moving. #fitness #motivation #healthylifestyle",
        "News Article: Local community center announces new programs for summer. Activities include swimming lessons, art classes, and sports camps. Registration opens next week. Contact center for more information.",
        "Poetry: The sun sets slowly, painting skies with gold and red. Birds return to nests, day gives way to night. Stars emerge one by one, lighting the darkness. Peace descends upon the world.",
        "Technical Manual Excerpt: To reset the device, press and hold the power button for 10 seconds. The indicator light will flash three times. Release the button and wait for the system to restart. This process takes approximately 2 minutes.",
        "Meeting Notes: Team discussed project timeline and deliverables. Action items: John to update documentation, Sarah to schedule client call, Mike to review budget. Next meeting scheduled for Friday at 2pm.",
        "FAQ Entry: Q: How do I change my password? A: Click on Settings, select Security, then Change Password. Enter your current password and new password twice. Click Save. You will receive a confirmation email."
    ]
    
    # Add all samples to training data
    texts.extend(invoice_samples)
    labels.extend(['Invoice'] * len(invoice_samples))
    
    texts.extend(resume_samples)
    labels.extend(['Resume'] * len(resume_samples))
    
    texts.extend(letter_samples)
    labels.extend(['Letter'] * len(letter_samples))
    
    texts.extend(report_samples)
    labels.extend(['Report'] * len(report_samples))
    
    texts.extend(other_samples)
    labels.extend(['Other'] * len(other_samples))
    
    return texts, labels


def train_and_save_model(texts, labels, model_path, vectorizer_path):
    """
    Train TF-IDF + Logistic Regression model and save to disk
    
    Args:
        texts: List of training text samples
        labels: List of corresponding category labels
        model_path: Where to save classifier.pkl
        vectorizer_path: Where to save vectorizer.pkl
    """
    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
    
    # Fit vectorizer and transform texts to feature vectors
    X = vectorizer.fit_transform(texts)
    
    # Train Logistic Regression classifier
    classifier = LogisticRegression(max_iter=1000, random_state=42)
    classifier.fit(X, labels)
    
    # Create models directory if it doesn't exist
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    # Save classifier
    with open(model_path, 'wb') as f:
        pickle.dump(classifier, f)
    
    # Save vectorizer
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    
    print(f"Model trained successfully!")
    print(f"Classifier saved to: {model_path}")
    print(f"Vectorizer saved to: {vectorizer_path}")
    print(f"Training samples: {len(texts)}")
    print(f"Categories: {set(labels)}")


if __name__ == '__main__':
    # Prepare training data
    texts, labels = prepare_training_data()
    
    # Define model paths
    model_path = 'ml/models/classifier.pkl'
    vectorizer_path = 'ml/models/vectorizer.pkl'
    
    # Train and save model
    train_and_save_model(texts, labels, model_path, vectorizer_path)
