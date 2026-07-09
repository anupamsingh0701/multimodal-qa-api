import os
import re
import base64
import logging
from typing import Optional
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import httpx
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("multimodal-qa-api")

app = FastAPI(
    title="IITM Online Degree Curation Cell - Multimodal QA API",
    description="Extracts answers from base64-encoded images based on natural language questions using Gemini or AIPipe.",
    version="1.0.0"
)

# Enable CORS for Cloudflare Worker and other clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request and Response schemas
class AnswerRequest(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded image data (PNG, JPEG, etc.), with or without data URI prefix.")
    question: str = Field(..., description="The question about the image content.")

class AnswerResponse(BaseModel):
    answer: str = Field(..., description="The extracted answer string.")

def sanitize_answer(answer: str) -> str:
    """
    Sanitizes the response answer. 
    For numeric answers, returns only the number without currency symbols, units, or commas.
    """
    val = answer.strip().strip("'\"` \n\r\t")
    
    # Remove leading currency symbols
    val = re.sub(r'^[$,€,£,¥,₩,₹,₽,元]\s*', '', val)
    
    # Remove trailing common units and currency codes if they follow a digit
    val = re.sub(
        r'(?<=\d)\s*(?:USD|EUR|GBP|JPY|INR|CAD|AUD|dollars|cents|items|students|points|percent|%|units|meters|kg|lbs|miles|km|hours|mins|seconds|secs)\b', 
        '', 
        val, 
        flags=re.IGNORECASE
    )
    val = re.sub(r'(?<=\d)\s*%', '', val)
    
    # If the remaining string contains commas, check if removing them forms a valid number
    if ',' in val:
        temp = val.replace(',', '')
        # Check if it looks like a number (e.g. 1234 or 1234.56)
        if re.match(r'^[+-]?\d+(?:\.\d+)?$', temp):
            val = temp
            
    return val.strip()

@app.post("/answer-image", response_model=AnswerResponse)
async def answer_image(req: AnswerRequest):
    aipipe_token = os.environ.get("AIPIPE_TOKEN")
    gemini_key = os.environ.get("GEMINI_API_KEY")

    use_aipipe = False
    token = ""

    if aipipe_token:
        use_aipipe = True
        token = aipipe_token
    elif gemini_key:
        token = gemini_key
        # If the key is not a standard Gemini/Google key format, treat it as AIPipe token
        if not (gemini_key.startswith("AIza") or gemini_key.startswith("AQ.") or "mock" in gemini_key or "test" in gemini_key):
            use_aipipe = True

    if not token:
        logger.error("No API token configured (neither AIPIPE_TOKEN nor GEMINI_API_KEY).")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="No API token configured on the server. Please set the AIPIPE_TOKEN or GEMINI_API_KEY environment variable."
        )

    question = req.question.strip()
    base64_data = req.image_base64.strip()
    
    if not question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The 'question' field cannot be empty."
        )
    if not base64_data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The 'image_base64' field cannot be empty."
        )

    # Clean up base64 prefix if present
    mime_type = "image/png"  # Default fallback
    if base64_data.startswith("data:"):
        try:
            parts = base64_data.split(";base64,")
            if len(parts) == 2:
                mime_header = parts[0]
                # Extract mime type, e.g. "data:image/png" -> "image/png"
                mime_type = mime_header.replace("data:", "")
                base64_data = parts[1]
            else:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid base64 data URI format."
                )
        except Exception as e:
            logger.error(f"Failed to parse base64 data URI: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to parse base64 data URI: {str(e)}"
            )

    # Basic base64 validation (check if it can be decoded)
    try:
        base64.b64decode(base64_data)
    except Exception as e:
        logger.error(f"Invalid base64 encoding: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The provided 'image_base64' is not a valid base64-encoded string."
        )

    # Prompt engineering: ensure strict format compliance
    system_instruction = (
        "You are an expert document data extraction assistant. "
        "Analyze the provided image and answer the user's question directly. "
        "Rules for your response:\n"
        "1. Provide only the extracted answer. Do not include introductory text, explanations, or markdown formatting.\n"
        "2. For numeric answers (like totals, counts, scores, prices, etc.), output ONLY the raw number (e.g., '4089.35' or '100'). "
        "Do not include currency symbols ($, €, £, etc.), units, commas as thousand separators, or words. "
        "For example, if the answer is '$1,234.56', output '1234.56'. If the answer is '100 students', output '100'.\n"
        "3. If the answer is text, return the exact text from the document.\n"
        "Strictly follow these rules."
    )

    if use_aipipe:
        # Resolve model name
        model_name = os.environ.get("AIPIPE_MODEL") or os.environ.get("GEMINI_MODEL") or "gpt-4o-mini"
        
        # Resolve base URL
        base_url = os.environ.get("AIPIPE_BASE_URL", "")
        if not base_url:
            if "/" in model_name:
                base_url = "https://aipipe.org/openrouter/v1"
            else:
                base_url = "https://aipipe.org/openai/v1"
                
        url = f"{base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json"
        }
        
        request_payload = {
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"Question: {question}\n\nSystem Instruction:\n{system_instruction}"
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{base64_data}"
                            }
                        }
                    ]
                }
            ],
            "temperature": 0.0,
            "max_tokens": 256
        }
        
        logger.info(f"Sending request to AIPipe URL: {url} with model: {model_name}")
        
        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                response = await client.post(url, json=request_payload, headers=headers)
                
                if response.status_code != 200:
                    logger.error(f"AIPipe API error (HTTP {response.status_code}): {response.text}")
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail=f"AIPipe API Error: {response.text}"
                    )
                    
                resp_json = response.json()
                raw_answer = resp_json["choices"][0]["message"]["content"]
                logger.info(f"Raw answer from AIPipe: {raw_answer!r}")
                
                sanitized = sanitize_answer(raw_answer)
                logger.info(f"Sanitized answer: {sanitized!r}")
                
                return AnswerResponse(answer=sanitized)
                
        except httpx.RequestError as exc:
            logger.error(f"Network error while connecting to AIPipe: {exc}")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Network error connecting to AI model proxy: {str(exc)}"
            )
            
    else:
        # Direct Gemini API pathway
        model_name = os.environ.get("GEMINI_MODEL", "gemini-1.5-flash")
        gemini_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={token}"

        request_payload = {
            "contents": [
                {
                    "parts": [
                        {
                            "inlineData": {
                                "mimeType": mime_type,
                                "data": base64_data
                            }
                        },
                        {
                            "text": f"Question: {question}"
                        }
                    ]
                }
            ],
            "systemInstruction": {
                "parts": [
                    {
                        "text": system_instruction
                    }
                ]
            },
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 256
            }
        }

        logger.info(f"Sending request to Gemini URL: {gemini_url} with model: {model_name}")

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(gemini_url, json=request_payload)
                
                if response.status_code != 200:
                    logger.error(f"Gemini API error (HTTP {response.status_code}): {response.text}")
                    err_detail = "Failed to communicate with Gemini API."
                    try:
                        err_json = response.json()
                        if "error" in err_json and "message" in err_json["error"]:
                            err_detail = f"Gemini API Error: {err_json['error']['message']}"
                    except Exception:
                        pass
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail=err_detail
                    )
                    
                resp_data = response.json()
                
                # Navigate candidates to extract text
                candidates = resp_data.get("candidates", [])
                if not candidates:
                    logger.warning("Gemini returned no candidates in response.")
                    return AnswerResponse(answer="")
                    
                first_candidate = candidates[0]
                parts = first_candidate.get("content", {}).get("parts", [])
                if not parts:
                    logger.warning("Gemini candidate contains no parts.")
                    return AnswerResponse(answer="")
                    
                raw_answer = parts[0].get("text", "")
                logger.info(f"Raw answer from Gemini: {raw_answer!r}")
                
                sanitized = sanitize_answer(raw_answer)
                logger.info(f"Sanitized answer: {sanitized!r}")
                
                return AnswerResponse(answer=sanitized)

        except httpx.RequestError as exc:
            logger.error(f"Network error while connecting to Gemini: {exc}")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Network error connecting to AI model: {str(exc)}"
            )
        except Exception as e:
            if isinstance(e, HTTPException):
                raise e
            logger.exception("Unexpected error occurred while processing request:")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"An unexpected server error occurred: {str(e)}"
            )

@app.get("/")
def health_check():
    aipipe_token = os.environ.get("AIPIPE_TOKEN")
    gemini_key = os.environ.get("GEMINI_API_KEY")
    
    auth_status = "missing"
    if aipipe_token:
        auth_status = "aipipe_configured"
    elif gemini_key:
        if not (gemini_key.startswith("AIza") or gemini_key.startswith("AQ.") or "mock" in gemini_key or "test" in gemini_key):
            auth_status = "aipipe_via_gemini_key"
        else:
            auth_status = "gemini_configured"
            
    return {
        "status": "healthy",
        "service": "IITM Multimodal QA API",
        "auth_type": auth_status,
        "model": os.environ.get("AIPIPE_MODEL") or os.environ.get("GEMINI_MODEL") or "gpt-4o-mini"
    }
