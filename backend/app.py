import os
import sqlite3
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
DATABASE = 'database.db'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# 1. Load OpenCV Face Detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 2. LOAD THE DUAL AI BRAINS (ENSEMBLE ARCHITECTURE)
try:
    print("🧠 Loading Dual-Brain AI Ensemble... this might take a few seconds...")
    mega_brain = tf.keras.models.load_model('models/mega_model.h5', compile=False)
    modern_brain = tf.keras.models.load_model('models/model.h5', compile=False)
    
    # Both models should have the exact same input size (128x128)
    model_input_shape = mega_brain.input_shape[1:3] 
    print(f"✅ Both AI Brains loaded successfully! Expects face size: {model_input_shape}")
except Exception as e:
    print(f"❌ ERROR LOADING MODELS: {e}")
    print("Did you put BOTH 'mega_model.h5' and 'model.h5' inside the 'models' folder?")
    mega_brain = None
    modern_brain = None

# --- DATABASE SETUP ---
def init_db():
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            filename TEXT NOT NULL,
            is_fake BOOLEAN NOT NULL,
            confidence REAL NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# --- AUTHENTICATION ROUTES ---
@app.route('/register', methods=['POST'])
def register():
    data = request.json
    username = data.get('username')
    email = data.get('email')
    password = data.get('password')

    if not username or not email or not password:
        return jsonify({'error': 'All fields are required'}), 400

    hashed_password = generate_password_hash(password)

    try:
        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()
        cursor.execute("INSERT INTO users (username, email, password) VALUES (?, ?, ?)", 
                       (username, email, hashed_password))
        conn.commit()
        return jsonify({'message': 'User registered successfully!'}), 201
    except sqlite3.IntegrityError:
        return jsonify({'error': 'Username or email already exists'}), 409
    finally:
        conn.close()

@app.route('/login', methods=['POST'])
def login():
    data = request.json
    username = data.get('username')
    password = data.get('password')

    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute("SELECT password FROM users WHERE username = ?", (username,))
    user = cursor.fetchone()
    conn.close()

    if user and check_password_hash(user[0], password):
        return jsonify({'message': 'Login successful', 'username': username}), 200
    else:
        return jsonify({'error': 'Invalid username or password'}), 401

# --- THE REAL AI DETECTION ROUTE ---
@app.route('/analyze', methods=['POST'])
def analyze_media():
    if not mega_brain or not modern_brain:
         return jsonify({'error': 'AI Models not loaded on server.'}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
        
    username = request.form.get('username', 'guest')
    file = request.files['file']
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)
    
    try:
        predictions_mega = []
        predictions_modern = []
        
        # --- VIDEO PROCESSING PATH ---
        if filepath.lower().endswith(('.mp4', '.mov', '.avi', '.mkv', '.webm', '.wmv', '.flv')):
            print(f"🎬 Video detected! Extracting frames for analysis...")
            cap = cv2.VideoCapture(filepath)
            frame_count = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: 
                    break # End of video
                
                # Analyze 1 frame every 15 frames
                if frame_count % 15 == 0:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
                    
                    if len(faces) > 0:
                        x, y, w, h = faces[0]
                        face_img = frame[y:y+h, x:x+w]
                        face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                        face_img = cv2.resize(face_img, model_input_shape)
                        face_img = face_img / 255.0
                        face_img = np.expand_dims(face_img, axis=0)
                        
                        # Get predictions from BOTH brains
                        pred_mega = mega_brain.predict(face_img, verbose=0)[0][0]
                        pred_modern = modern_brain.predict(face_img, verbose=0)[0][0]
                        
                        predictions_mega.append(pred_mega)
                        predictions_modern.append(pred_modern)
                        
                frame_count += 1
                
                # Cap at 10 successful face extractions
                if len(predictions_mega) >= 10:
                    break
                    
            cap.release()
            
            if len(predictions_mega) == 0:
                return jsonify({'error': 'No human faces could be clearly detected in the video.'}), 400
                
            # Average the predictions for the final video scores
            final_pred_mega = sum(predictions_mega) / len(predictions_mega)
            final_pred_modern = sum(predictions_modern) / len(predictions_modern)

        # --- IMAGE PROCESSING PATH ---
        else:
            print("📸 Image detected! Analyzing single frame...")
            frame = cv2.imread(filepath)
            if frame is None:
                return jsonify({'error': 'Could not read image file.'}), 400
                
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(faces) == 0:
                return jsonify({'error': 'No human faces detected.'}), 400
                
            x, y, w, h = faces[0]
            face_img = frame[y:y+h, x:x+w]
            face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            face_img = cv2.resize(face_img, model_input_shape)
            face_img = face_img / 255.0
            face_img = np.expand_dims(face_img, axis=0)
            
            # Predict using BOTH brains
            final_pred_mega = mega_brain.predict(face_img, verbose=0)[0][0]
            final_pred_modern = modern_brain.predict(face_img, verbose=0)[0][0]

        # --- THE ENSEMBLE PREDICTION MATH ---
        pred_mega = float(final_pred_mega)
        pred_modern = float(final_pred_modern)
        
        # Less than 0.5 means Fake!
        is_fake_mega = bool(pred_mega < 0.5)
        is_fake_modern = bool(pred_modern < 0.5)

        # ENSEMBLE LOGIC: If EITHER brain thinks it's fake, it is marked FAKE.
        is_fake = is_fake_mega or is_fake_modern

        # --- CALCULATE CONFIDENCE FOR THE UI ---
        if is_fake:
            # Calculate the confidence of whichever brain caught it
            conf_mega = (1.0 - pred_mega) * 100 if is_fake_mega else 0
            conf_modern = (1.0 - pred_modern) * 100 if is_fake_modern else 0
            
            # The final score is the highest confidence between the two brains
            confidence = max(conf_mega, conf_modern)
            raw_prob = (pred_mega * 100) if conf_mega > conf_modern else (pred_modern * 100)
            
            # Print to terminal so you can see WHICH brain caught it!
            if is_fake_modern and not is_fake_mega:
                print(f"🚨 CAUGHT BY MODERN BRAIN (ChatGPT/Diffusion) | Confidence: {confidence:.1f}%")
            elif is_fake_mega and not is_fake_modern:
                print(f"🚨 CAUGHT BY MEGA BRAIN (Face-Swap/GAN) | Confidence: {confidence:.1f}%")
            else:
                print(f"🚨 BOTH BRAINS AGREE: This is a Deepfake! | Confidence: {confidence:.1f}%")
                
        else:
            # If BOTH say it is real, we average their realness scores together
            confidence = ((pred_mega * 100) + (pred_modern * 100)) / 2
            raw_prob = confidence
            print(f"✅ Both brains agree this is an AUTHENTIC human. | Confidence: {confidence:.1f}%")

        confidence = round(confidence, 1)
        raw_prob = round(raw_prob, 1)

        # Save scan to database
        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()
        cursor.execute("INSERT INTO scans (username, filename, is_fake, confidence) VALUES (?, ?, ?, ?)",
                       (username, file.filename, is_fake, confidence))
        conn.commit()
        conn.close()

        return jsonify({
            'fake': is_fake,
            'confidence': confidence,
            'rawProb': raw_prob
        })
        
    except Exception as e:
        print(f"SERVER ERROR: {e}")
        return jsonify({'error': str(e)}), 500
    finally:
        # Clean up the file so your hard drive doesn't fill up
        if os.path.exists(filepath):
            os.remove(filepath)

if __name__ == '__main__':
    print("AI Server Running on port 5000...")
    app.run(debug=True, port=5000)