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
    "Amharic": {"female": "am-ET-MekdesNeural", "male": "am-ET-AmehaNeural"},
    "Afaan Oromoo": {"female": "am-ET-MekdesNeural", "male": "am-ET-AmehaNeural"},
    "Tigrinya": {"female": "am-ET-MekdesNeural", "male": "am-ET-AmehaNeural"},
    "Somali": {"female": "so-SO-UbaxNeural", "male": "so-SO-MuuseNeural"},
    "Wolaytta": {"female": "am-ET-MekdesNeural", "male": "am-ET-AmehaNeural"},
    "Sidama": {"female": "am-ET-MekdesNeural", "male": "am-ET-AmehaNeural"},
    "Gurage": {"female": "am-ET-MekdesNeural", "male": "am-ET-AmehaNeural"},
    "Hadiyya": {"female": "am-ET-MekdesNeural", "male": "am-ET-AmehaNeural"},
    "Afar": {"female": "so-SO-UbaxNeural", "male": "so-SO-MuuseNeural"},
    "English": {"female": "en-US-AriaNeural", "male": "en-US-GuyNeural"},
    "Arabic": {"female": "ar-SA-ZariyahNeural", "male": "ar-SA-HamedNeural"},
    "French": {"female": "fr-FR-DeniseNeural", "male": "fr-FR-HenriNeural"},
    "Chinese": {"female": "zh-CN-XiaoxiaoNeural", "male": "zh-CN-YunxiNeural"},
    "Spanish": {"female": "es-ES-ElviraNeural", "male": "es-ES-AlvaroNeural"},
    "German": {"female": "de-DE-KatjaNeural", "male": "de-DE-ConradNeural"},
    "Italian": {"female": "it-IT-ElsaNeural", "male": "it-IT-DiegoNeural"},
    "Russian": {"female": "ru-RU-SvetlanaNeural", "male": "ru-RU-DmitryNeural"},
    "Turkish": {"female": "tr-TR-EmelNeural", "male": "tr-TR-AhmetNeural"},
    "Hindi": {"female": "hi-IN-SwaraNeural", "male": "hi-IN-MadhurNeural"},
    "Swahili": {"female": "sw-KE-ZuriNeural", "male": "sw-KE-RafikiNeural"}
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

async def generate_audio(text: str, target_lang: str, gender: str = "female", rate: str = "+0%") -> str:
    if not text or not text.strip():
        return ""
    try:
        cleanup_old_audio()
        lang_voices = VOICE_MAP.get(target_lang, {"female": "en-US-AriaNeural", "male": "en-US-GuyNeural"})
        voice_name = lang_voices.get(gender, lang_voices["female"])
        filename = f"{uuid.uuid4()}.mp3"
        filepath = os.path.join(AUDIO_DIR, filename)
        communicate = edge_tts.Communicate(text.strip(), voice_name, rate=rate)
        await communicate.save(filepath)
        return f"/audio/{filename}"
    except Exception:
        return ""

def parse_gemini_json(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.replace("```json", "").replace("```", "").strip()
    return json.loads(cleaned)

class TextTranslateRequest(BaseModel):
    text: str
    source_lang: str
    target_lang: str
    gender: str = "female"
    rate: str = "+0%"

@app.get("/")
async def read_index():
    return FileResponse("index.html")

@app.post("/translate-voice")
async def translate_voice(
    audio: UploadFile = File(...),
    source_lang: str = Form(...),
    target_lang: str = Form(...),
    gender: str = Form("female"),
    rate: str = Form("+0%")
):
    try:
        audio_bytes = await audio.read()
        if not audio_bytes:
            return JSONResponse({"error": "ባዶ ድምጽ ተልኳል"}, status_code=400)
        raw_mime = (audio.content_type or "audio/webm").split(";")[0].strip()
        if not raw_mime.startswith("audio/"):
            raw_mime = "audio/webm"

        prompt = f"""
        Listen to this {source_lang} audio carefully.
        1. Transcribe exactly what was said in {source_lang}.
        2. Translate it naturally into {target_lang}.
        Return ONLY valid JSON in this exact format:
        {{"original": "transcribed text", "translated": "translated text"}}
        """
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type=raw_mime),
                prompt
            ],
            config=types.GenerateContentConfig(response_mime_type="application/json")
        )
        result = parse_gemini_json(response.text)
        original_text = result.get("original", "")
        translated_text = result.get("translated", "")
        audio_url = await generate_audio(translated_text, target_lang, gender, rate)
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
            model="gemini-3.5-flash-lite",
            contents=prompt
        )
        translated_text = response.text.strip()
        audio_url = await generate_audio(translated_text, req.target_lang, req.gender, req.rate)
        return JSONResponse({
            "original_text": req.text,
            "translated_text": translated_text,
            "audio_url": audio_url
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/translate-image")
async def translate_image(
    image: UploadFile = File(...),
    target_lang: str = Form(...),
    gender: str = Form("female"),
    rate: str = Form("+0%")
):
    try:
        img_bytes = await image.read()
        mime_type = (image.content_type or "image/jpeg").split(";")[0].strip()
        if not mime_type.startswith("image/"):
            mime_type = "image/jpeg"

        prompt = f"""
        Look at this image carefully.
        If there is text in the image, transcribe the text and translate it naturally into {target_lang}.
        If there is no text in the image, briefly describe what you see in {target_lang}.
        Return ONLY valid JSON in this exact format:
        {{"original": "extracted text or brief description", "translated": "translated text"}}
        """
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type=mime_type),
                prompt
            ],
            config=types.GenerateContentConfig(response_mime_type="application/json")
        )
        result = parse_gemini_json(response.text)
        original_text = result.get("original", "📷 Image")
        translated_text = result.get("translated", "")
        
        if not translated_text:
            return JSONResponse({"error": "ምንም ትርጉም አልተገኘም"}, status_code=400)
            
        audio_url = await generate_audio(translated_text, target_lang, gender, rate)
        return JSONResponse({
            "original_text": original_text,
            "translated_text": translated_text,
            "audio_url": audio_url
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
