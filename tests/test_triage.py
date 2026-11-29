import io
import json
import os
import tempfile
import unittest
import uuid
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


_TEST_DATABASE = tempfile.TemporaryDirectory()
_AUTH_ENV_KEYS = ("AUTH_DB_PATH", "JWT_SECRET_KEY", "ADMIN_EMAIL", "ADMIN_PASSWORD")
_ORIGINAL_AUTH_ENV = {key: os.environ.get(key) for key in _AUTH_ENV_KEYS}
os.environ["AUTH_DB_PATH"] = str(Path(_TEST_DATABASE.name) / "users.sqlite3")
os.environ["JWT_SECRET_KEY"] = "triage-tests-use-a-non-production-secret"
os.environ["ADMIN_EMAIL"] = ""
os.environ["ADMIN_PASSWORD"] = ""

import server

server.GROQ_API_KEY = "test-key"
server.os.environ.pop("ELEVENLABS_API_KEY", None)


def tearDownModule():
    _TEST_DATABASE.cleanup()
    for key, value in _ORIGINAL_AUTH_ENV.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


class TriageTests(unittest.TestCase):
    def analyze_with_severity(self, severity, emergency_contact="", emergency_result=None):
        client = server.app.test_client()
        signup = client.post("/api/auth/signup", json={
            "name": "Triage Test",
            "phone": "+15551234567",
            "email": f"{uuid.uuid4().hex}@example.test",
            "password": "triage-test-password",
        })
        self.assertEqual(signup.status_code, 201)
        headers = {"Authorization": f"Bearer {signup.json['access_token']}"}
        severity_result = {
            "severity": severity,
            "confidence": "medium",
            "reason": "Prompt clinical review is appropriate.",
            "keywords": [],
            "image_findings": "",
            "recommended_action": "Seek clinical review.",
        }
        with patch.object(server, "agentic_complete", return_value=("Assessment.", [])), \
             patch.object(server, "classify_severity", return_value=severity_result), \
             patch.object(server, "text_to_speech_with_gtts", return_value=None), \
             patch.object(
                 server.ec,
                 "trigger_emergency",
                 return_value=emergency_result or {"success": True, "call_sid": "CA123"},
             ) as trigger:
            response = client.post(
                "/api/analyze",
                headers=headers,
                data={"text": "Symptoms", "emergency_contact": emergency_contact},
            )
        return response, trigger

    def test_moderate_and_critical_call_the_supplied_emergency_contact(self):
        for severity in ("moderate", "critical"):
            with self.subTest(severity=severity):
                response, trigger = self.analyze_with_severity(
                    severity, emergency_contact="+15551234567"
                )
                self.assertEqual(response.status_code, 200, response.json)
                self.assertTrue(response.json["auto_called"])
                trigger.assert_called_once()
                self.assertEqual(
                    trigger.call_args.kwargs["to_number"], "+15551234567"
                )

    def test_mild_and_uncertain_results_do_not_call(self):
        for severity in ("mild", "uncertain"):
            with self.subTest(severity=severity):
                response, trigger = self.analyze_with_severity(
                    severity, emergency_contact="+15551234567"
                )
                self.assertEqual(response.status_code, 200, response.json)
                self.assertFalse(response.json["auto_called"])
                trigger.assert_not_called()

    def test_moderate_without_contact_does_not_call(self):
        response, trigger = self.analyze_with_severity("moderate")
        self.assertEqual(response.status_code, 200, response.json)
        self.assertFalse(response.json["auto_called"])
        trigger.assert_not_called()

    def test_sms_only_result_is_not_reported_as_a_call(self):
        response, trigger = self.analyze_with_severity(
            "critical",
            emergency_contact="+15551234567",
            emergency_result={"success": True, "sms_sid": "SM123"},
        )
        self.assertEqual(response.status_code, 200, response.json)
        self.assertFalse(response.json["auto_called"])
        self.assertEqual(response.json["emergency_result"]["sms_sid"], "SM123")
        trigger.assert_called_once()

    def test_analysis_passes_uploaded_image_to_severity_classifier(self):
        client = server.app.test_client()
        signup = client.post("/api/auth/signup", json={
            "name": "Image Test",
            "phone": "+15557654321",
            "email": f"{uuid.uuid4().hex}@example.test",
            "password": "triage-test-password",
        })
        self.assertEqual(signup.status_code, 201)
        headers = {"Authorization": f"Bearer {signup.json['access_token']}"}
        captured = {}

        def classify(query, response, user_content):
            captured["content"] = user_content
            return {
                "severity": "moderate",
                "confidence": "medium",
                "reason": "Prompt clinical review is appropriate.",
                "keywords": ["rash"],
                "image_findings": "Visible redness; cause cannot be established from the image.",
                "recommended_action": "Arrange clinical review.",
            }

        with patch.object(server, "agentic_complete", return_value=("Possible explanation.", [])), \
             patch.object(server, "classify_severity", side_effect=classify), \
             patch.object(server, "text_to_speech_with_gtts", return_value=None):
            response = client.post(
                "/api/analyze",
                headers=headers,
                data={"image": (io.BytesIO(b"png test data"), "skin.png", "image/png")},
            )

        self.assertEqual(response.status_code, 200, response.json)
        self.assertEqual(response.json["severity"], "moderate")
        image_part = next(part for part in captured["content"] if part["type"] == "image_url")
        self.assertTrue(image_part["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_image_uses_vision_model_for_triage(self):
        image_part = {
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64,dGVzdA=="},
        }
        output = {
            "severity": "moderate",
            "confidence": "medium",
            "reason": "Prompt clinical review is appropriate.",
            "keywords": ["rash"],
            "image_findings": "Visible redness.",
            "recommended_action": "Arrange clinical review.",
        }
        completion = SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(output))
            )]
        )
        with patch.object(server, "Groq") as groq:
            groq.return_value.chat.completions.create.return_value = completion
            result = server.classify_severity(
                "Skin redness", "Preliminary text assessment.", [image_part]
            )

        request = groq.return_value.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], server.VISION_MODEL)
        self.assertEqual(request["messages"][1]["content"][1], image_part)
        self.assertEqual(result["severity"], "moderate")

    def test_invalid_or_low_confidence_result_is_not_mild(self):
        with patch.object(server, "Groq") as groq:
            groq.return_value.chat.completions.create.return_value = SimpleNamespace(
                choices=[SimpleNamespace(
                    message=SimpleNamespace(content="not JSON")
                )]
            )
            invalid = server.classify_severity("Symptoms", "Assessment.")
        self.assertEqual(invalid["severity"], "uncertain")

        low_confidence_result = {
            "severity": "mild",
            "confidence": "low",
            "reason": "Not enough information.",
            "keywords": [],
            "image_findings": "No image was provided.",
            "recommended_action": "Wait and see.",
        }
        completion = SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(low_confidence_result))
            )]
        )
        with patch.object(server, "Groq") as groq:
            groq.return_value.chat.completions.create.return_value = completion
            result = server.classify_severity("Symptoms", "Assessment.")
        self.assertEqual(result["severity"], "uncertain")
        self.assertIn("low confidence", result["reason"])

    def test_chat_page_requires_signup_and_renders_profile_with_jinja(self):
        client = server.app.test_client()
        self.assertEqual(client.get("/").status_code, 302)
        self.assertEqual(client.get("/").headers["Location"], "/login")

        signup = client.post("/api/auth/signup", json={
            "name": "Jamie Patient",
            "phone": "+15551234567",
            "email": f"{uuid.uuid4().hex}@example.test",
            "password": "triage-test-password",
        })
        self.assertEqual(signup.status_code, 201, signup.json)
        page = client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"Jamie Patient", page.data)
        self.assertIn(b"+15551234567", page.data)
        self.assertNotIn(b"{{ user.name }}", page.data)
        self.assertEqual(client.get("/static/index.html").status_code, 404)

    def test_admin_can_see_saved_patient_query_and_user_cannot(self):
        client = server.app.test_client()
        email = f"{uuid.uuid4().hex}@example.test"
        signup = client.post("/api/auth/signup", json={
            "name": "Alex Patient",
            "phone": "+15559876543",
            "email": email,
            "password": "triage-test-password",
        })
        self.assertEqual(signup.status_code, 201, signup.json)
        patient_headers = {"Authorization": f"Bearer {signup.json['access_token']}"}

        severity_result = {
            "severity": "moderate",
            "confidence": "medium",
            "reason": "Clinical review is recommended.",
            "keywords": [],
            "image_findings": "",
            "recommended_action": "Arrange clinical review.",
        }
        with patch.object(server, "agentic_complete", return_value=("Assessment details.", [])), \
             patch.object(server, "classify_severity", return_value=severity_result), \
             patch.object(server, "text_to_speech_with_gtts", return_value=None), \
             patch.object(
                 server.ec,
                 "trigger_emergency",
                 return_value={"success": True, "call_sid": "CA123"},
             ):
            analyzed = client.post(
                "/api/analyze",
                headers=patient_headers,
                data={"text": "Persistent cough", "emergency_contact": "+15550001111"},
            )
        self.assertEqual(analyzed.status_code, 200, analyzed.json)
        self.assertEqual(client.get("/api/admin/queries").status_code, 401)
        self.assertEqual(
            client.get("/api/admin/queries", headers=patient_headers).status_code, 403
        )

        with closing(server.auth_database()) as db, db:
            db.execute("UPDATE users SET role = 'admin' WHERE email = ?", (email,))
        admin_login = client.post("/api/auth/login", json={
            "email": email,
            "password": "triage-test-password",
        })
        self.assertEqual(admin_login.status_code, 200, admin_login.json)
        admin_headers = {"Authorization": f"Bearer {admin_login.json['access_token']}"}
        result = client.get("/api/admin/queries", headers=admin_headers)
        self.assertEqual(result.status_code, 200, result.json)
        self.assertEqual(result.json["total"], 1)
        query = result.json["queries"][0]
        self.assertEqual(query["name"], "Alex Patient")
        self.assertEqual(query["phone"], "+15559876543")
        self.assertEqual(query["email"], email)
        self.assertEqual(query["query"], "Persistent cough")
        self.assertEqual(query["doctor_response"], "Assessment details.")
        self.assertEqual(query["severity"], "moderate")
        self.assertEqual(query["emergency_contact"], "+15550001111")
        self.assertEqual(client.get("/admin").status_code, 200)

    def test_public_lookup_cache_hit_skips_external_lookup(self):
        cached_result = '{"articles":[{"title":"Cached result"}]}'
        with patch.object(server.mcp._tool_cache, "get", return_value=cached_result), \
             patch.object(server.mcp, "_dispatch_tool_uncached") as uncached:
            result = server.mcp.dispatch_tool(
                "search_pubmed", {"query": "general headache treatment"}
            )
        self.assertEqual(result, cached_result)
        uncached.assert_not_called()

    def test_redis_cache_hashes_lookup_input_and_sets_expiry(self):
        cache = server.mcp._RedisToolCache()
        cache.client = Mock()
        arguments = {"query": "patient-specific search"}
        cache_key = cache._key("search_pubmed", arguments)
        self.assertNotIn("patient-specific search", cache_key)

        cache.set("search_pubmed", arguments, '{"articles":[]}')

        cache.client.set.assert_called_once_with(
            cache_key, '{"articles":[]}', ex=cache.TTL_SECONDS["search_pubmed"]
        )

    def test_chroma_search_returns_indexed_document_chunks(self):
        store = server.mcp._store
        label = next(iter(store.doc_texts))
        query = store.doc_texts[label][:250]
        results = store.search(query, top_k=1)
        self.assertTrue(results)
        self.assertEqual(results[0]["source"], label)

    def test_old_system_sqlite_uses_compatible_sqlite_module(self):
        legacy_sqlite = SimpleNamespace(sqlite_version_info=(3, 34, 1))
        compatible_sqlite = SimpleNamespace(
            sqlite_version_info=(3, 45, 1),
            sqlite_version="3.45.1",
        )
        original_sqlite = server.mcp.sys.modules["sqlite3"]
        with patch.object(server.mcp, "sqlite3", legacy_sqlite), \
             patch.dict(server.mcp.sys.modules, {"pysqlite3": compatible_sqlite}):
            try:
                result = server.mcp._ensure_chroma_sqlite()
                self.assertIs(result, compatible_sqlite)
                self.assertIs(server.mcp.sys.modules["sqlite3"], compatible_sqlite)
            finally:
                server.mcp.sys.modules["sqlite3"] = original_sqlite


if __name__ == "__main__":
    unittest.main()
