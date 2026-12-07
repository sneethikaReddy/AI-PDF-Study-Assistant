
import os
import time
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("API key not found. Check your .env file.")

else:
    client = genai.Client(api_key=api_key)

    for attempt in range(3):
        try:
            print(f"Connecting to Gemini... Attempt {attempt + 1}")

            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents="Explain binary search in two simple sentences."
            )

            print("\nGemini connected successfully!")
            print(response.text)
            break

        except Exception as e:
            print("\nGemini connection failed:")
            print(type(e).__name__, str(e))

            if attempt < 2:
                wait_time = 2 ** (attempt + 1)
                print(f"Retrying in {wait_time} seconds...")
                time.sleep(wait_time)

            else:
                print("All attempts failed.")

        finally:
            if attempt == 2:
                client.close()
