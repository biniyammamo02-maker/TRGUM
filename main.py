import os
import time
import json
import uuid
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google import genai
from google.genai import types
import edge_tts
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

AUDIO_DIR = "audio_out"
os.makedirs(AUDIO_DIR, exist_ok=True)
app.mount("/audio", StaticFiles(directory=AUDIO_DIR), name="audio")

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

VOICE_MAP = {
    "Amharic": "am-ET-MekdesNeural",
    "Afaan Oromoo": "am-ET-AmehaNeural",
    "Tigrinya": "am-ET-MekdesNeural",
    "Somali": "so-SO-UbaxNeural",
    "Wolaytta": "am-ET-AmehaNeural",
    "Sidama": "am-ET-MekdesNeural",
    "Gurage": "am-ET-AmehaNeural",
    "Hadiyya": "am-ET-MekdesNeural",
    "Afar": "so-SO-MuuseNeural",
    "English": "en-US-AriaNeural",
    "Arabic": "ar-SA-ZariyahNeural",
    "French": "fr-FR-DeniseNeural",
    "Chinese": "zh-CN-XiaoxiaoNeural",
    "Spanish": "es-ES-ElviraNeural",
    "German": "de-DE-KatjaNeural",
    "Italian": "it-IT-ElsaNeural",
    "Russian": "ru-RU-SvetlanaNeural",
    "Turkish": "tr-TR-EmelNeural",
    "Hindi": "hi-IN-SwaraNeural",
    "Swahili": "sw-KE-ZuriNeural"
}

def cleanup_old_audio():
    now = time.time()
    for fname in os.listdir(AUDIO_DIR):
        fpath = os.path.join(AUDIO_DIR, fname)
        if os.path.isfile(fpath) and now - os.path.getmtime(fpath) > 300:
            try:
                os.remove(fpath)
            except Exception:
                pass

async def generate_audio(text: str, target_lang: str) -> str:
    cleanup_old_audio()
    voice_name = VOICE_MAP.get(target_lang, "en-US-AriaNeural")
    filename = f"{uuid.uuid4()}.mp3"
    filepath = os.path.join(AUDIO_DIR, filename)
    communicate = edge_tts.Communicate(text, voice_name)
    await communicate.save(filepath)
    return f"/audio/{filename}"

class TextTranslateRequest(BaseModel):
    text: str
    source_lang: str
    target_lang: str

@app.get("/")
async def read_index():
    return FileResponse("index.html")

@app.post("/translate-voice")
async def translate_voice(
    audio: UploadFile = File(...),
    source_lang: str = Form(...),
    target_lang: str = Form(...)
):
    try:
        audio_bytes = await audio.read()
        mime_type = audio.content_type or "audio/webm"
        prompt = f"""
        Listen to this {source_lang} audio carefully.
        1. Transcribe exactly what was said in {source_lang}.
        2. Translate it naturally into {target_lang}.
        Return ONLY valid JSON in this exact format:
        {{"original": "transcribed text", "translated": "translated text"}}
        """
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                prompt
            ],
            config=types.GenerateContentConfig(response_mime_type="application/json")
        )
        result = json.loads(response.text.strip())
        original_text = result.get("original", "")
        translated_text = result.get("translated", "")
        audio_url = await generate_audio(translated_text, target_lang)
        return JSONResponse({
            "original_text": original_text,
            "translated_text": translated_text,
            "audio_url": audio_url
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/translate-text")
async def translate_text(req: TextTranslateRequest):
    try:
        prompt = f"""
        Translate this {req.source_lang} text directly and naturally into {req.target_lang}. 
        Return ONLY the translated text without any extra explanation, markdown, or quotes.
        Text: {req.text}
        """
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        translated_text = response.text.strip()
        audio_url = await generate_audio(translated_text, req.target_lang)
        return JSONResponse({
            "original_text": req.text,
            "translated_text": translated_text,
            "audio_url": audio_url
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
