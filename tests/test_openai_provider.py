"""Exercise the SDK without sending documents or credentials over the network."""
import importlib
import json
import os
import unittest
from unittest.mock import patch

import httpx2 as httpx

import config

extraction = importlib.import_module("src.03_extraction")
embedding = importlib.import_module("src.04_embedding")


class ProviderTest(unittest.TestCase):
    @patch.dict(os.environ, {"OPENAI_API_KEY": "public-key"}, clear=True)
    @patch.object(config, "OPENAI_PROVIDER", "openai")
    def test_public_client(self):
        with config.make_openai_client() as client:
            self.assertEqual(client.base_url.host, "api.openai.com")
            self.assertEqual(client.api_key, "public-key")

    @patch.object(config, "OPENAI_PROVIDER", "azure")
    @patch.dict(os.environ, {"OPENAI_API_KEY": "public-key"}, clear=True)
    def test_missing_azure_settings_never_fall_back_to_public(self):
        with self.assertRaisesRegex(SystemExit, "AZURE_OPENAI_API_KEY"):
            config.make_openai_client()
        os.environ["AZURE_OPENAI_API_KEY"] = "azure-key"
        with self.assertRaisesRegex(SystemExit, "AZURE_OPENAI_ENDPOINT"):
            config.make_openai_client()

    @patch.object(config, "OPENAI_PROVIDER", "azure")
    @patch.object(config, "LLM_MODEL", "chat-deployment")
    @patch.object(config, "EMBEDDING_MODEL", "vector-deployment")
    @patch.dict(os.environ, {"AZURE_OPENAI_API_KEY": "azure-key"}, clear=True)
    def test_azure_requests(self):
        root = "https://example.openai.azure.com/"
        passage = {"passage_id": "P00001", "citation": "Example", "page": 1, "text": "Test passage."}

        def reply(request, **kwargs):
            self.assertEqual(request.headers["authorization"], "Bearer azure-key")
            body = json.loads(request.content)
            if request.url.path.endswith("/chat/completions"):
                self.assertEqual(str(request.url), root + "openai/v1/chat/completions")
                self.assertEqual(body["model"], "chat-deployment")
                self.assertEqual(body["response_format"]["type"], "json_schema")
                data = {"choices": [{"finish_reason": "stop", "message": {
                    "role": "assistant", "content": '{"facts":[]}'}}]}
            else:
                self.assertEqual(str(request.url), root + "openai/v1/embeddings")
                self.assertEqual(body["model"], "vector-deployment")
                data = {"data": [{"index": 0, "embedding": [1.0, 0.0]}]}
            return httpx.Response(200, json=data, request=request)

        with patch.object(httpx.Client, "send", side_effect=reply):
            os.environ["AZURE_OPENAI_ENDPOINT"] = root
            with config.make_openai_client() as client:
                self.assertEqual(extraction.extract_facts(client, passage)[0], [])
            os.environ["AZURE_OPENAI_ENDPOINT"] = root + "openai/v1/"
            with embedding.make_client() as client:
                self.assertEqual(embedding.embed(client, ["hello"]), [[1.0, 0.0]])
