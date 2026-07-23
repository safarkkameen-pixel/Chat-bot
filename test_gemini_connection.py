"""
Quick sanity check that GOOGLE_API_KEY is set correctly and can reach Gemini.
"""

import os
import sys

from dotenv import load_dotenv
load_dotenv()

api_key = os.environ.get("GOOGLE_API_KEY")

if not api_key:
    print("❌ GOOGLE_API_KEY is not set.")
    print('   Check your .env file has: GOOGLE_API_KEY=your_key')
    sys.exit(1)

try:
    import google.generativeai as genai
except ImportError:
    print("❌ google-generativeai not installed.")
    print("   Run: pip install -r requirements.txt")
    sys.exit(1)

genai.configure(api_key=api_key)

try:
    model = genai.GenerativeModel("gemini-2.0-flash")
    response = model.generate_content("Say hello in exactly five words.")
    print("✅ Connected to Gemini successfully.")
    print("   Response:", response.text.strip())
except Exception as e:
    print("❌ Connection failed:", e)
    sys.exit(1)