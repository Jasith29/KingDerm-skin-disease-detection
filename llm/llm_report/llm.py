"""
llm_report/llm.py
───────────────────
Generates explanation and precautions sections of the PDF report
using Hugging Face Inference Providers.
"""

import time
from huggingface_hub import InferenceClient
from huggingface_hub.errors import HfHubHTTPError
from backend.config import settings


# Supported instruction model through Together provider
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


print("=" * 50)
print("HF KEY:", settings.HUGGINGFACE_API_KEY[:10] + "..." if settings.HUGGINGFACE_API_KEY else None)

_client = None

if settings.HUGGINGFACE_API_KEY:
    print("[OK] Hugging Face key loaded")

    _client = InferenceClient(
        provider="together",
        api_key=settings.HUGGINGFACE_API_KEY
    )

else:
    print("[ERROR] Hugging Face key NOT loaded")

print("=" * 50)



def _build_prompt(full_name, severity, confidence, is_uncertain):

    if is_uncertain:
        return (
            "You are writing a patient-friendly skin lesion screening report.\n\n"
            "The AI model could not confidently classify the image.\n\n"
            "Respond EXACTLY in this format:\n\n"
            "EXPLANATION: <2-3 simple sentences explaining that the result is uncertain>\n"
            "PRECAUTIONS: <2-3 sentences explaining dermatologist consultation and monitoring steps>\n\n"
            "Do not diagnose. Do not use markdown."
        )


    return (
        f"You are writing a patient-friendly skin lesion screening report.\n\n"
        f"AI prediction: {full_name}\n"
        f"Severity: {severity}\n"
        f"Confidence: {confidence:.1f}%\n\n"

        "Respond EXACTLY in this format:\n\n"

        f"EXPLANATION: <3-4 simple sentences explaining what {full_name} "
        "generally means. Mention this is an AI screening result, not a final diagnosis>\n\n"

        f"PRECAUTIONS: <3-4 sentences with practical precautions for {severity} "
        "severity. Include dermatologist advice, skin monitoring, sun protection "
        "and warning signs>\n\n"

        "Do not use markdown. Use simple language."
    )



def _parse_response(text, fallback):

    if "EXPLANATION:" in text and "PRECAUTIONS:" in text:

        exp_part, prec_part = text.split("PRECAUTIONS:", 1)

        return {
            "explanation": exp_part.replace("EXPLANATION:", "").strip(),
            "precautions": prec_part.strip()
        }


    return {
        "explanation": text.strip(),
        "precautions": fallback["precautions"]
    }




def generate_report_narrative(
    full_name: str,
    disease_code: str,
    confidence: float,
    severity: str,
    is_uncertain: bool,
):

    print("\n==============================")
    print("generate_report_narrative() called")
    print("Disease:", full_name)
    print("Confidence:", confidence)
    print("Severity:", severity)
    print("==============================")


    fallback = {

        "explanation":
            "AI-generated explanation is temporarily unavailable.",

        "precautions":
            "Please consult a dermatologist for proper evaluation and follow medical advice."
    }



    if _client is None:
        return fallback



    prompt = _build_prompt(
        full_name,
        severity,
        confidence,
        is_uncertain
    )


    last_error = None


    for attempt in range(3):

        try:

            print("Sending request to Hugging Face...")


            response = _client.chat_completion(

                model=MODEL_ID,

                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],

                max_tokens=400,

                temperature=0.5
            )


            print("Response received")


            text = response.choices[0].message.content


            print("Generated text:")
            print(text)


            return _parse_response(
                text,
                fallback
            )



        except HfHubHTTPError as e:

            print("HF HTTP ERROR:", e)

            last_error = e


            if attempt < 2:
                print("Retrying...")
                time.sleep(3)



        except Exception as e:

            print("GENERAL ERROR:", repr(e))

            last_error = e

            break



    return {

        "explanation":
            f"AI explanation unavailable ({type(last_error).__name__})",

        "precautions":
            fallback["precautions"]
    }