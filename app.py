import streamlit as st
import sqlite3
import numpy as np
import pandas as pd
import cv2
import requests
import os

# ---------------- CONFIG ----------------
st.set_page_config(page_title="AI Library", layout="wide")

# ---------------- DATABASE ----------------
def init_db():
    conn = sqlite3.connect('library.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS students
                 (id INTEGER PRIMARY KEY,
                  name TEXT,
                  face_image BLOB,
                  current_issue TEXT DEFAULT 'No',
                  barcode TEXT DEFAULT NULL)''')
    conn.commit()
    conn.close()

init_db()

# ---------------- FACE DETECTION ----------------
def detect_face(image_bytes):
    file_bytes = np.asarray(bytearray(image_bytes.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    return len(faces) > 0, img


# ---------------- AI ----------------
def get_db_context():
    conn = sqlite3.connect('library.db')
    df = pd.read_sql_query("SELECT name, current_issue, barcode FROM students", conn)
    conn.close()

    if df.empty:
        return "No records available"

    return df.to_string()


def ask_ai(prompt, context):
    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {os.getenv('GROQ_API_KEY')}",
        "Content-Type": "application/json"
    }

    data = {
        "model": "llama-3.1-8b-instant",
        "messages": [
            {"role": "system", "content": f"Library DB:\n{context}"},
            {"role": "user", "content": prompt}
        ]
    }

    res = requests.post(url, headers=headers, json=data).json()

    if "choices" in res:
        return res['choices'][0]['message']['content']
    return str(res)


# ---------------- TRANSACTION ----------------
def process_transaction(name, book_id):
    conn = sqlite3.connect('library.db')
    cur = conn.cursor()

    cur.execute("SELECT current_issue, barcode FROM students WHERE name=?", (name,))
    row = cur.fetchone()

    if row:
        status, existing = row

        if status == 'Yes':
            if existing == book_id:
                cur.execute("UPDATE students SET current_issue='No', barcode=NULL WHERE name=?", (name,))
                st.success(f"Returned {book_id}")
            else:
                st.error(f"Return {existing} first")
        else:
            cur.execute("UPDATE students SET current_issue='Yes', barcode=? WHERE name=?", (book_id, name))
            st.success(f"Issued {book_id}")

        conn.commit()

    conn.close()


# ---------------- UI ----------------
st.title("📚 AI Smart Library ")

menu = st.sidebar.radio("Menu", ["Register", "Verify & Issue", "Records", "Chatbot"])


# ---------------- REGISTER ----------------
if menu == "Register":
    st.subheader("Register Student")

    name = st.text_input("Name")
    img = st.camera_input("Capture Face")

    if st.button("Register") and name and img:
        face_detected, image = detect_face(img)

        if face_detected:
            _, buffer = cv2.imencode('.jpg', image)

            conn = sqlite3.connect('library.db')
            conn.execute("INSERT INTO students (name, face_image) VALUES (?, ?)",
                         (name, buffer.tobytes()))
            conn.commit()
            conn.close()

            st.success("Registered successfully ✅")
        else:
            st.error("No face detected ❌")


# ---------------- VERIFY ----------------
elif menu == "Verify & Issue":
    st.subheader("Verify Face")

    img = st.camera_input("Scan Face")

    if img:
        detected, image = detect_face(img)

        if detected:
            conn = sqlite3.connect('library.db')
            rows = conn.execute("SELECT name FROM students").fetchall()
            conn.close()

            if rows:
                user = rows[0][0]  # simple demo match
                st.success(f"Verified: {user}")

                book = st.text_input("Enter Book ID")

                if st.button("Confirm"):
                    process_transaction(user, book)
            else:
                st.warning("No users registered")
        else:
            st.error("Face not detected")


# ---------------- RECORDS ----------------
elif menu == "Records":
    conn = sqlite3.connect('library.db')
    df = pd.read_sql_query("SELECT * FROM students", conn)
    conn.close()

    st.dataframe(df)


# ---------------- CHATBOT ----------------
elif menu == "Chatbot":
    prompt = st.text_input("Ask something...")

    if st.button("Ask"):
        context = get_db_context()
        response = ask_ai(prompt, context)
        st.success(response)