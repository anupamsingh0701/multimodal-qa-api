# Multimodal QA API Server

A FastAPI service that accepts a base64-encoded image and a question, and returns the answer extracted from the image.

## API Specification

- **Endpoint**: `POST /answer-image`
- **Request Format**: `{"image_base64": "...", "question": "..."}`
- **Response Format**: `{"answer": "..."}`

## Deployment

1. Add environment variables on Render:
   - `AIPIPE_TOKEN`: Your AIPipe API token (to use AIPipe proxy).
   - *OR* `GEMINI_API_KEY`: Your Gemini API key (to call Gemini directly).
   - `GEMINI_MODEL`: The model to use (default: `gemini-2.5-flash`).
2. Deploy using the included `Dockerfile`.
