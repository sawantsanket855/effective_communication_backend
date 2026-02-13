from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from dotenv import load_dotenv
import os
import json
import uuid
import difflib
import re
import wave
import subprocess
import requests

from vosk import Model, KaldiRecognizer

import firebase_admin
from firebase_admin import credentials, firestore

# ============================
# LOAD ENV VARIABLES
# ============================

load_dotenv()

firebase_json = os.getenv("FIREBASE_SERVICE_ACCOUNT")

if not firebase_json:
    raise ValueError("FIREBASE_SERVICE_ACCOUNT missing in .env")

if not firebase_admin._apps:
    cred = credentials.Certificate(json.loads(firebase_json))
    firebase_admin.initialize_app(cred)

db = firestore.client()

# ============================
# FASTAPI APP
# ============================

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================
# LOAD VOSK MODEL ONCE
# ============================

MODEL_PATH = "vosk-model-small-en-us-0.15"

print("Loading Vosk model...")
VOSK_MODEL = Model(MODEL_PATH)
print("Vosk model loaded successfully!")

# ============================
# REQUEST MODEL
# ============================

class TaskRequest(BaseModel):
    userId: str
    courseId: str
    dayId: str
    taskId: str

# ============================
# TOKENIZER
# ============================

def tokenize_with_index(text):
    tokens = []
    for m in re.finditer(r"\b\w+\b", text.lower()):
        tokens.append({
            "word": m.group(),
            "start": m.start(),
            "end": m.end()
        })
    return tokens

# ============================
# SPEECH TO TEXT
# ============================

def get_spoken_text(firebase_url):

    uid = str(uuid.uuid4())
    m4a_file = f"{uid}.m4a"
    wav_file = f"{uid}.wav"

    try:
        r = requests.get(firebase_url, stream=True)
        r.raise_for_status()

        with open(m4a_file, "wb") as f:
            for chunk in r.iter_content(8192):
                f.write(chunk)

        subprocess.run([
            "ffmpeg",
            "-y",
            "-i", m4a_file,
            "-ac", "1",
            "-ar", "16000",
            "-sample_fmt", "s16",
            wav_file
        ])

        result = []

        with wave.open(wav_file, "rb") as wf:
            rec = KaldiRecognizer(VOSK_MODEL, wf.getframerate())
            rec.SetWords(False)

            while True:
                data = wf.readframes(4000)
                if len(data) == 0:
                    break
                if rec.AcceptWaveform(data):
                    result.append(json.loads(rec.Result()).get("text", ""))

            result.append(json.loads(rec.FinalResult()).get("text", ""))

        return " ".join(result)

    finally:
        if os.path.exists(m4a_file):
            os.remove(m4a_file)
        if os.path.exists(wav_file):
            os.remove(wav_file)

# ============================
# MAIN API (LIKE DJANGO)
# ============================

@app.post("/update_mistake_recording")
def update_mistake_recording(req: TaskRequest):

    print("update_mistake_recording called")

    task_ref = (
        db.collection("UserData")
        .document(req.userId)
        .collection("Courses")
        .document(req.courseId)
        .collection("DayWiseData")
        .document(req.dayId)
        .collection("Task")
        .document(req.taskId)
    )

    doc = task_ref.get()

    if not doc.exists:
        return {"error": "Task not found"}

    task_data = doc.to_dict()

    documentId = task_data.get("documentId")
    taskType = task_data.get("taskType")
    firebaseRecordingUrl = task_data.get("recording")

    content_ref = db.collection(taskType).document(documentId)
    content_doc = content_ref.get()

    if not content_doc.exists:
        return {"error": "Original content not found"}

    actual_content = content_doc.to_dict().get("content")

    spoken_text = get_spoken_text(firebaseRecordingUrl)

    orig_tokens = tokenize_with_index(actual_content)
    spok_tokens = tokenize_with_index(spoken_text)

    orig_words = [t["word"] for t in orig_tokens]
    spok_words = [t["word"] for t in spok_tokens]

    matcher = difflib.SequenceMatcher(None, orig_words, spok_words)

    replacedCount = insertedCount = missingCount = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "delete":
            missingCount += (i2 - i1)
        elif tag == "insert":
            insertedCount += (j2 - j1)
        elif tag == "replace":
            replacedCount += (i2 - i1)

    total = replacedCount + insertedCount + missingCount
    accuracy = int(100 - (total / len(orig_tokens) * 100))

    task_ref.update({
        "accuracy": accuracy,
        "spokenText": spoken_text,
        "errorCount": {
            "replacedCount": replacedCount,
            "insertedCount": insertedCount,
            "missingCount": missingCount
        },
        "isMistakesAvailable": True
    })
    print(accuracy)

    return {"success": True, "accuracy": accuracy}
