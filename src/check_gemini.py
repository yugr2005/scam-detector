# check_gemini.py
# lists every gemini "flash" model our key can use and tests each one,
# so if one model is overloaded (503) we can see which others work
# run from the main project folder: python src/check_gemini.py

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if api_key is None:
    print("No API key found. Make sure the .env file exists in the project folder.")
    exit()

# timeout so a stuck model doesn't hang the script (in milliseconds)
client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60000))

# only the text "flash" models (fast + on the free tier), skip image/audio/tts ones
names = [m.name.replace("models/", "") for m in client.models.list()]
flash_models = [n for n in names if "flash" in n and not any(x in n for x in ["image", "tts", "audio", "live"])]
print("flash models found:", flash_models, "\n")

for model in flash_models:
    try:
        response = client.models.generate_content(model=model, contents="Reply with exactly: ok")
        print(f"WORKS   {model}  -> {response.text.strip()[:20]}")
    except Exception as e:
        print(f"FAILED  {model}  -> {str(e)[:70]}")