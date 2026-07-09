import os
import json
import base64
import unittest
from unittest.mock import patch, AsyncMock, MagicMock
from fastapi.testclient import TestClient

# Mock the environment variable before importing the app
os.environ["GEMINI_API_KEY"] = "mock-api-key"

from multimodal_qa import app, sanitize_answer

class TestMultimodalQA(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        # Create a dummy base64 string for testing (representing 1x1 transparent PNG)
        self.dummy_base64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="

    def test_health_check(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["service"], "IITM Multimodal QA API")
        self.assertEqual(data["auth_type"], "gemini_configured")

    def test_sanitize_answer(self):
        # Numeric values with currency and units
        self.assertEqual(sanitize_answer(" $4089.35 "), "4089.35")
        self.assertEqual(sanitize_answer("4089.35 USD"), "4089.35")
        self.assertEqual(sanitize_answer("€ 850.00"), "850.00")
        self.assertEqual(sanitize_answer("£9,042.00"), "9042.00")  # Should remove commas
        self.assertEqual(sanitize_answer(" 100 students "), "100")
        self.assertEqual(sanitize_answer(" 45.2% "), "45.2")
        
        # Text values (should preserve letters, numbers and special characters)
        self.assertEqual(sanitize_answer("Acme-1234"), "Acme-1234")
        self.assertEqual(sanitize_answer("Global-9988 Logistics"), "Global-9988 Logistics")
        self.assertEqual(sanitize_answer("John Doe"), "John Doe")

    @patch("httpx.AsyncClient.post")
    def test_answer_image_success(self, mock_post):
        # Configure mock response from Gemini API
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": " $4089.35 USD "}
                        ]
                    }
                }
            ]
        }
        mock_post.return_value = mock_response

        # Call endpoint
        payload = {
            "image_base64": self.dummy_base64,
            "question": "What is the total?"
        }
        headers = {"Origin": "https://example.com"}
        response = self.client.post("/answer-image", json=payload, headers=headers)
        
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["answer"], "4089.35") # Must be stripped/sanitized
        
        # Verify CORS headers
        self.assertIn("access-control-allow-origin", response.headers)
        self.assertIn(response.headers["access-control-allow-origin"], ["*", "https://example.com"])

    @patch("httpx.AsyncClient.post")
    def test_answer_image_with_data_uri_prefix(self, mock_post):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "Acme Corp"}
                        ]
                    }
                }
            ]
        }
        mock_post.return_value = mock_response

        # Base64 with data URI prefix
        prefixed_base64 = f"data:image/png;base64,{self.dummy_base64}"
        payload = {
            "image_base64": prefixed_base64,
            "question": "Who is the vendor?"
        }
        response = self.client.post("/answer-image", json=payload)
        
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["answer"], "Acme Corp")

    @patch("httpx.AsyncClient.post")
    def test_answer_image_aipipe_success(self, mock_post):
        # Configure mock response from AIPipe chat completions API
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": " $4089.35 USD "
                    }
                }
            ]
        }
        mock_post.return_value = mock_response

        # Call endpoint with AIPIPE_TOKEN in env
        with patch.dict(os.environ, {"AIPIPE_TOKEN": "mock-aipipe-token"}):
            payload = {
                "image_base64": self.dummy_base64,
                "question": "What is the total?"
            }
            response = self.client.post("/answer-image", json=payload)
            
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["answer"], "4089.35") # Must be stripped/sanitized

    def test_answer_image_missing_api_key(self):
        # Temporarily clear api key
        with patch.dict(os.environ, {}, clear=True):
            payload = {
                "image_base64": self.dummy_base64,
                "question": "What is the total?"
            }
            response = self.client.post("/answer-image", json=payload)
            self.assertEqual(response.status_code, 500)
            self.assertIn("No API token configured", response.json()["detail"])

    def test_answer_image_invalid_base64(self):
        payload = {
            "image_base64": "not-valid-base64-!!!",
            "question": "What is the total?"
        }
        response = self.client.post("/answer-image", json=payload)
        self.assertEqual(response.status_code, 400)
        self.assertIn("not a valid base64-encoded string", response.json()["detail"])

    def test_answer_image_empty_fields(self):
        # Test empty question
        payload = {
            "image_base64": self.dummy_base64,
            "question": ""
        }
        response = self.client.post("/answer-image", json=payload)
        self.assertEqual(response.status_code, 400)
        
        # Test empty image_base64
        payload = {
            "image_base64": "",
            "question": "What is the total?"
        }
        response = self.client.post("/answer-image", json=payload)
        self.assertEqual(response.status_code, 400)

if __name__ == "__main__":
    unittest.main()
