import io
import json
import os
import time
from datetime import datetime
from typing import Dict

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
}

LANG_NAMES = {
    "en-IN": "English (Indian accent)",
    "ta-IN": "Tamil",
}

MODELS_TO_TRY = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
]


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
    """Generates a clear MP3 voice note in English or Tamil."""
    gtts_lang = LANG_CODE_MAP.get(lang, "en")
    mp3_fp = io.BytesIO()
    tts = gTTS(text=text, lang=gtts_lang, slow=False)
    tts.write_to_fp(mp3_fp)
    mp3_fp.seek(0)
    return StreamingResponse(mp3_fp, media_type="audio/mpeg")


@app.post("/api/translate-question")
async def translate_question(req: TranslateRequest):
    """Translates an English Google Form question/heading into natural Tamil using Gemini."""
    target = LANG_CODE_MAP.get(req.target_lang, "en")
    if target == "en":
        return {"translated_text": req.text}

    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        client = genai.Client(api_key=api_key)
        prompt = (
            "Translate the following Google Form text from English into natural, polite Tamil script (தமிழ்). "
            "Keep any leading question numbers like '1.' or '2.'. "
            "Return ONLY the Tamil translation, with no extra explanation or quotes.\n\n"
            f"Text: {req.text}"
        )
        for model_name in MODELS_TO_TRY:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                translated = (response.text or "").strip().strip('"').strip("'")
                if translated:
                    return {"translated_text": translated}
            except Exception:
                continue

    # Fallback to GoogleTranslator if Gemini is temporarily unavailable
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
    """Sends real recorded audio to Gemini. Outputs Tamil script in Tamil mode, or English in English mode."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is not set in the environment.",
        )

    audio_bytes = await audio.read()
    if not audio_bytes:
        return {"transcript": "", "english_value": ""}

    mime_type = (audio.content_type or "audio/webm").split(";")[0].strip()

    if source_lang == "ta-IN":
        prompt = f"""
You are a voice form-filling assistant for Tamil users.
The user is answering a Google Form question (in Tamil mode). They may speak in Tamil, English, or a mix of both (Thanglish).

Google Form Question: "{question}"

Listen carefully to the audio and do the following:
1. Transcribe accurately what the user said.
2. Convert/translate/transliterate their answer into clean, natural TAMIL SCRIPT (தமிழ்) to type into the form input box.
   - Even if the user speaks in English, write names, cities, occupations, and colleges in Tamil script (e.g., "Darshan Senthilkumar" -> "தர்ஷன் செந்தில்குமார்", "Mithra" -> "மித்ரா", "Chennai" -> "சென்னை", "Panimalar Engineering College" -> "பனிமலர் பொறியியல் கல்லூரி").
3. Remove conversational filler (e.g., "My name is Mithra" or "Ennoda peyar Mithra" -> "மித்ரா").
4. Exception for numbers: If the question asks for a phone number, pincode, age, or ID number, output DIGITS ONLY (e.g., "9842130524").
5. Exception for email: If the question asks for an email address, output a clean lowercase English email with "@" and "." and NO spaces (e.g., "darshanofficial@gmail.com").
6. If the audio is silent or unintelligible, return empty strings.

Return ONLY valid JSON:
{{"transcript": "what the user said", "english_value": "clean Tamil answer for the form"}}
"""
    else:
        prompt = f"""
You are a voice form-filling assistant for Indian users.
The user is answering an English Google Form question by speaking in English (Indian accent).

Google Form Question: "{question}"

Listen carefully to the audio and do the following:
1. Transcribe accurately what the user said.
2. Convert their answer into the exact clean English value to type into the Google Form input box.
3. Pay special attention to Indian personal names (e.g., Mithra, Dharshan, Senthilkumar), Indian college/institution names (e.g., Panimalar, Vaishnav, SRM, VIT), and Indian cities.
4. Remove conversational filler (e.g., "My name is Mithra" -> "Mithra").
5. If the question asks for a phone number, pincode, age, or ID number: output DIGITS ONLY (e.g., "9842130524").
6. If the question asks for an email address: output a clean lowercase email with "@" and "." and NO spaces (e.g., "darshanofficial@gmail.com").
7. If the audio is silent or unintelligible, return empty strings.

Return ONLY valid JSON:
{{"transcript": "what the user said", "english_value": "clean English answer for the form"}}
"""

    client = genai.Client(api_key=api_key)
    last_error = None

    for model_name in MODELS_TO_TRY:
        try:
            response = client.models.generate_content(
                model=model_name,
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
            last_error = e
            err_str = str(e)
            if "503" in err_str or "UNAVAILABLE" in err_str or "429" in err_str:
                time.sleep(1.5)
                continue
            break

    raise HTTPException(status_code=500, detail=f"Gemini audio error: {str(last_error)}")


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
