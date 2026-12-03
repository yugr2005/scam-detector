# quick check that our Gemini API key works
# run from the project folder: python src/check_gemini.py

import os
from dotenv import load_dotenv
from google import genai

# load_dotenv reads the .env file and puts GEMINI_API_KEY into the environment
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if api_key is None:
    print("No API key found. Make sure the .env file exists in the project folder.")
    exit()

client = genai.Client(api_key=api_key)
response = client.models.generate_content(
    model="gemini-3.8-flash",
    contents="Reply with exactly: connection works"
)
print(response.text)