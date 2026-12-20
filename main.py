import io
import json
import os
import re
from datetime import datetime
from typing import Dict, Optional

from deep_translator import GoogleTranslator
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from google import genai
from google.genai import types
from gtts import gTTS
from pydantic import BaseModel

app = FastAPI(title="Google Forms Multilingual Voice Assistant API (Gemini Audio)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

LANG_CODE_MAP = {
    "en-IN": "en",
    "ta-IN": "ta",
    "hi-IN": "hi",
    "te-IN": "te",
    "ml-IN": "ml",
}

LANG_NAMES = {
    "en-IN": "English (Indian accent)",
    "ta-IN": "Tamil",
    "hi-IN": "Hindi",
    "te-IN": "Telugu",
    "ml-IN": "Malayalam",
}


class TranslateRequest(BaseModel):
    text: str
    target_lang: str = "ta-IN"


class FormSubmission(BaseModel):
    language: str
    data: Dict[str, str]


@app.get("/")
async def home():
    has_key = bool(os.getenv("GEMINI_API_KEY"))
    return {
        "status": "running",
        "gemini_audio_enabled": has_key,
        "message": "Multilingual Voice Form API is live! Open /docs to test endpoints.",
    }


@app.get("/api/speak")
async def speak_text(
    text: str = Query(...),
    lang: str = Query("ta-IN"),
):
    """Generates a clear MP3 voice note in English, Tamil, Hindi, Telugu, or Malayalam."""
    gtts_lang = LANG_CODE_MAP.get(lang, "en")
    mp3_fp = io.BytesIO()
    tts = gTTS(text=text, lang=gtts_lang, slow=False)
    tts.write_to_fp(mp3_fp)
    mp3_fp.seek(0)
    return StreamingResponse(mp3_fp, media_type="audio/mpeg")


@app.post("/api/translate-question")
async def translate_question(req: TranslateRequest):
    """Translates an English Google Form question into the user's native language."""
    target = LANG_CODE_MAP.get(req.target_lang, "en")
    if target == "en":
        return {"translated_text": req.text}
    try:
        translated = GoogleTranslator(source="en", target=target).translate(req.text)
        return {"translated_text": translated}
    except Exception:
        return {"translated_text": req.text}


@app.post("/api/audio-to-english")
async def audio_to_english(
    audio: UploadFile = File(...),
    question: str = Form(...),
    source_lang: str = Form("ta-IN"),
):
    """Sends real recorded audio directly to Gemini for accurate Indian names, emails, numbers, and native languages."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is not set in the terminal.",
        )

    audio_bytes = await audio.read()
    if not audio_bytes:
        return {"transcript": "", "english_value": ""}

    mime_type = (audio.content_type or "audio/webm").split(";")[0].strip()
    lang_name = LANG_NAMES.get(source_lang, "Tamil")

    prompt = f"""
You are a voice form-filling assistant for Indian users.
The user is answering an English Google Form question by speaking in {lang_name} (they may also mix English words).

Google Form Question: "{question}"

Listen carefully to the audio and do the following:
1. Transcribe accurately what the user said.
2. Convert/translate their answer into the exact clean English value to type into the Google Form input box.
3. Pay special attention to Indian personal names (e.g., Mithra, Dharshan, Senthilkumar), Indian college/institution names (e.g., Panimalar, Vaishnav, SRM, VIT), and Indian cities.
4. Remove conversational filler (e.g., "My name is Mithra" or "Ennoda peyar Mithra" -> "Mithra").
5. If the question asks for a phone number, Aadhaar, pincode, age, or ID number: output DIGITS ONLY (e.g., "nine eight four..." -> "984...").
6. If the question asks for an email address: output a clean lowercase email with "@" and "." and NO spaces (e.g., "dharshan official at gmail dot com" -> "dharshanofficial@gmail.com").
7. If the audio is silent or unintelligible, return empty strings.

Return ONLY valid JSON:
{{"transcript": "what the user said", "english_value": "clean English answer for the form"}}
"""

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                prompt,
            ],
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        data = json.loads(response.text)
        return {
            "transcript": str(data.get("transcript", "")).strip(),
            "english_value": str(data.get("english_value", "")).strip(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini audio error: {str(e)}")


@app.post("/api/submit")
async def submit_form(payload: FormSubmission):
    """Saves submitted forms locally to submissions.json."""
    record = {
        "submitted_at": datetime.now().isoformat(),
        "language": payload.language,
        "data": payload.data,
    }
    file_path = "submissions.json"
    existing = []
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            try:
                existing = json.load(f)
            except json.JSONDecodeError:
                existing = []
    existing.append(record)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)
    return {"status": "saved", "total_submissions": len(existing)}
