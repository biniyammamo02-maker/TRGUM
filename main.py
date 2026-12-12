import os
import uuid
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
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

os.makedirs("audio_out", exist_ok=True)
app.mount("/audio", StaticFiles(directory="audio_out"), name="audio")

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

VOICE_MAP = {
    # የኢትዮጵያ ቋንቋዎች (Ethiopian Languages)
    "Amharic": "am-ET-MekdesNeural",
    "Afaan Oromoo": "am-ET-AmehaNeural",
    "Tigrinya": "am-ET-MekdesNeural",
    "Somali": "so-SO-UbaxNeural",
    "Wolaytta": "am-ET-AmehaNeural",
    "Sidama": "am-ET-MekdesNeural",
    "Gurage": "am-ET-AmehaNeural",
    "Hadiyya": "am-ET-MekdesNeural",
    "Afar": "so-SO-MuuseNeural",
    
    # ዋና ዋና የውጭ ቋንቋዎች (International Languages)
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
        
        prompt = f"""
        Listen to this {source_lang} audio carefully. 
        Translate what is being said directly and naturally into {target_lang}. 
        Return ONLY the translated text without any extra explanation, markdown, or quotes.
        """
        
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type="audio/webm"),
                prompt
            ]
        )
        
        translated_text = response.text.strip()
        
        voice_name = VOICE_MAP.get(target_lang, "en-US-AriaNeural")
        filename = f"{uuid.uuid4()}.mp3"
        filepath = os.path.join("audio_out", filename)
        
        communicate = edge_tts.Communicate(translated_text, voice_name)
        await communicate.save(filepath)
        
        return JSONResponse({
            "translated_text": translated_text,
            "audio_url": f"/audio/{filename}"
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
