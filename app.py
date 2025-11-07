import numpy as np
import pandas as pd
import pymysql
pymysql.install_as_MySQLdb()
import MySQLdb
from flask import Flask, request, render_template, session, send_file, jsonify
from recamandation_code import recondation_fn
from datetime import datetime
import io

app = Flask(__name__)
app.secret_key = 'your_super_secret_key'

FEATURE_NAMES = [
    "Age (years)", "Blood Pressure (mm/Hg)", "Specific Gravity", "Albumin (0-5)",
    "Sugar (0-5)", "Red Blood Cells (0/1)", "Pus Cell (0/1)", "Pus Cell Clumps (0/1)",
    "Bacteria (0/1)", "Blood Glucose (mgs/dl)", "Blood Urea (mgs/dl)",
    "Serum Creatinine (mgs/dl)", "Sodium (mEq/L)", "Potassium (mEq/L)",
    "Hemoglobin (gms)", "Packed Cell Volume", "WBC Count (cells/cumm)",
    "RBC Count (millions/cmm)", "Hypertension (0/1)", "Diabetes Mellitus (0/1)",
    "Coronary Artery Disease (0/1)", "Appetite (0/1)", "Pedal Edema (0/1)", "Anemia (0/1)"
]

def db_connect():
    """Establishes a connection to the database."""
    return MySQLdb.connect(host="localhost", user="root", passwd="", db="ddbb")

@app.route('/')
def home():
    return render_template('login.html')

@app.route('/logedin', methods=['POST'])
def logedin():
    username = request.form['username']
    password = request.form['password']

    db = db_connect()
    cursor = db.cursor()
    # Improved: Fetch only the specific user for better performance and security
    cursor.execute("SELECT password FROM user_register WHERE user = %s", [username])
    user_account = cursor.fetchone()
    db.close()

    if user_account and user_account[0] == password:
        session['loggedin_user'] = username
        return render_template('crop.html')
    else:
        return render_template('login.html', error="Invalid username or password.")

@app.route('/register', methods=['POST'])
def register():
    username = request.form['username']
    password = request.form['password']

    db = db_connect()
    cursor = db.cursor()
    # Improved: Check only if the specific user exists
    cursor.execute("SELECT user FROM user_register WHERE user = %s", [username])
    
    if cursor.fetchone():
        db.close()
        return render_template('login.html', error="This email is already registered.")
    else:
        sql = "INSERT INTO user_register(user, password) VALUES (%s, %s)"
        cursor.execute(sql, (username, password))
        db.commit()
        db.close()
        return render_template('login.html', success="Registration successful! Please log in.")

@app.route('/crop')
def crop():
    # Ensure user is logged in to access the dashboard
    if 'loggedin_user' in session:
        return render_template('crop.html')
    return redirect(url_for('home'))


@app.route('/crop/predict1', methods=['POST'])
def predict1():
    if 'loggedin_user' not in session:
        return redirect(url_for('home'))
        
    form_values = [x for x in request.form.values()]
    
    try:
        features = [float(val) if val else 0 for val in form_values]
    except ValueError:
        return render_template('crop.html', error="Please fill all 24 fields with valid numbers.")

    if len(features) != 24:
        return render_template('crop.html', error=f"Expected 24 fields, but received {len(features)}. Please fill out the entire form.")

    prediction, probabilities = recondation_fn(features)

    # --- BUG FIX STARTS HERE ---
    # Convert NumPy types to standard Python types before storing in session
    predicted_class = int(np.argmax(probabilities))
    confidence_score = float(round(np.max(probabilities) * 100, 2))
    # --- BUG FIX ENDS HERE ---
    
    if predicted_class == 1:
        result_status = "Test is Positive"
        prediction_class = "prediction-positive"
    else:
        result_status = "Test is Negative"
        prediction_class = "prediction-negative"

    session['last_prediction'] = {
        'form_data': form_values,
        'result_status': result_status,
        'confidence_score': confidence_score,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    chart_data = {
        'serum_creatinine': { 'value': features[11], 'normal_max': 1.2 },
        'hemoglobin': { 'value': features[14], 'normal_min': 13.5 },
        'blood_glucose': { 'value': features[9], 'normal_max': 140 }
    }

    return render_template(
        'crop.html', 
        result_status=result_status,
        confidence_score=confidence_score,
        prediction_class=prediction_class,
        form_data=dict(zip(FEATURE_NAMES, form_values)), # Pass as a dictionary for easier access
        chart_data=chart_data
    )

@app.route('/download_report')
def download_report():
    if 'loggedin_user' not in session:
        return redirect(url_for('home'))
        
    prediction_data = session.get('last_prediction')
    if not prediction_data:
        return "No prediction data found to download.", 404
        
    report_content = "--- Kidney Health Prediction Report ---\n\n"
    report_content += f"Report Generated: {prediction_data['timestamp']}\n"
    report_content += "---------------------------------------\n\n"
    report_content += "PATIENT INPUT DATA:\n"
    for name, value in zip(FEATURE_NAMES, prediction_data['form_data']):
        report_content += f"- {name}: {value}\n"
    report_content += "\n---------------------------------------\n"
    report_content += "PREDICTION RESULT:\n"
    report_content += f"- Status: {prediction_data['result_status']}\n"
    report_content += f"- Confidence: {prediction_data['confidence_score']}%\n"
    report_content += "\n--- End of Report ---\n"
    
    buffer = io.BytesIO()
    buffer.write(report_content.encode('utf-8'))
    buffer.seek(0)
    
    return send_file(
        buffer,
        as_attachment=True,
        download_name='kidney_health_report.txt',
        mimetype='text/plain'
    )

@app.route('/ask_ai', methods=['POST'])
def ask_ai():
    if 'loggedin_user' not in session:
        return jsonify({'answer': 'Authentication required.'}), 401
        
    user_question = request.json.get('question', '').lower()
    
    if 'hemoglobin' in user_question:
        response = "Hemoglobin is a protein in your red blood cells that carries oxygen. For adults, a normal level is typically 13.5 g/dL or higher. Low levels may indicate anemia, which is common in chronic kidney disease."
    elif 'creatinine' in user_question:
        response = "Serum creatinine is a blood test that measures how well your kidneys are filtering waste. A normal level is typically 1.2 mg/dL or lower. Higher levels can be a sign that the kidneys are not functioning properly."
    elif 'blood pressure' in user_question or 'bp' in user_question:
        response = "High blood pressure (hypertension) can damage the blood vessels in your kidneys, reducing their ability to function. Managing blood pressure is a key part of maintaining kidney health."
    elif 'diet' in user_question or 'food' in user_question:
        response = "For kidney health, it's often recommended to follow a diet low in sodium, phosphorus, and potassium. Always consult a doctor for personalized advice."
    elif 'symptoms' in user_question:
        response = "Early symptoms of kidney disease can be subtle, but may include fatigue, swelling in the legs (edema), changes in urination, and high blood pressure. If you have concerns, it's very important to speak with a healthcare professional."
    else:
        response = "I can provide general information about terms like 'hemoglobin', 'creatinine', 'blood pressure', 'diet', and 'symptoms'. Please remember, I am an AI assistant and not a medical professional. You should always consult a doctor for medical advice."
        
    return jsonify({'answer': response})

if __name__ == "__main__":
    app.run(debug=True)

