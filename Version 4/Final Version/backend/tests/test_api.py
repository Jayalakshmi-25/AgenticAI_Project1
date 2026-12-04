import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

TEMP_DIR = tempfile.TemporaryDirectory()
os.environ["RETAIL_DB_PATH"] = os.path.join(TEMP_DIR.name, "test.sqlite3")
os.environ["OPENAI_API_KEY"] = ""

from fastapi.testclient import TestClient

from app.database import get_table_counts, initialize_database
from app.main import app


class RetailSupportApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        initialize_database()
        cls.client_context = TestClient(app)
        cls.client = cls.client_context.__enter__()
        response = cls.client.post(
            "/auth/login",
            json={"email": "demo@retail.test", "password": "Demo123!"},
        )
        cls.token = response.json()["access_token"]
        cls.headers = {"Authorization": f"Bearer {cls.token}"}
        session_response = cls.client.post(
            "/chat/sessions",
            headers=cls.headers,
            json={"title": "Test conversation"},
        )
        cls.session_id = session_response.json()["session_id"]

    @classmethod
    def tearDownClass(cls):
        cls.client_context.__exit__(None, None, None)
        TEMP_DIR.cleanup()

    def test_seed_contains_one_thousand_rows_per_demo_table(self):
        self.assertEqual(
            get_table_counts(),
            {"customers": 1000, "products": 1000, "orders": 1000, "order_items": 1000},
        )

    def test_database_migrates_chat_messages_without_session_ids(self):
        legacy_path = os.path.join(TEMP_DIR.name, "legacy.sqlite3")
        connection = sqlite3.connect(legacy_path)
        connection.execute(
            """
            CREATE TABLE chat_messages (
                id INTEGER PRIMARY KEY,
                user_id INTEGER NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                intent TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO chat_messages (user_id, question, answer, intent, created_at)
            VALUES (1, 'Old question', 'Old answer', 'policy', '2025-01-01T00:00:00+00:00')
            """
        )
        connection.commit()
        connection.close()

        original_path = os.environ["RETAIL_DB_PATH"]
        os.environ["RETAIL_DB_PATH"] = legacy_path
        try:
            initialize_database()
            connection = sqlite3.connect(legacy_path)
            row = connection.execute(
                "SELECT session_id FROM chat_messages WHERE question = 'Old question'"
            ).fetchone()
            connection.close()
            self.assertIsNotNone(row[0])
        finally:
            os.environ["RETAIL_DB_PATH"] = original_path

    def test_login_rejects_bad_credentials(self):
        response = self.client.post(
            "/auth/login",
            json={"email": "demo@retail.test", "password": "not-the-password"},
        )
        self.assertEqual(response.status_code, 401)

    def test_chat_requires_login(self):
        response = self.client.post("/chat", json={"message": "Where is my order?"})
        self.assertEqual(response.status_code, 401)

    def test_order_question_uses_customer_scoped_order(self):
        response = self.client.post(
            "/chat",
            headers=self.headers,
            json={
                "message": "Can you check my latest order?",
                "session_id": self.session_id,
            },
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["intent"], "order")
        self.assertIn("order #1", payload["answer"].lower())
        self.assertEqual(payload["llm_mode"], "local-demo")

    def test_return_question_uses_return_policy(self):
        response = self.client.post(
            "/chat",
            headers=self.headers,
            json={"message": "How do I return an item?", "session_id": self.session_id},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["intent"], "returns")
        self.assertIn("30 days", response.json()["answer"])

    def test_stream_reports_specialist_and_response_progress(self):
        response = self.client.post(
            "/chat/stream",
            headers=self.headers,
            json={
                "message": "Where is my latest order?",
                "session_id": self.session_id,
            },
        )
        self.assertEqual(response.status_code, 200)
        events = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
        payloads = [__import__("json").loads(event) for event in events]
        agents = [item["agent"] for item in payloads if item["type"] == "progress"]
        self.assertEqual(
            agents,
            ["intent_agent", "order_agent", "response_agent"],
        )
        self.assertEqual(payloads[-1]["type"], "answer")

    def test_chat_history_is_scoped_to_session_and_user(self):
        created = self.client.post(
            "/chat",
            headers=self.headers,
            json={
                "message": "What is your shipping policy?",
                "session_id": self.session_id,
            },
        )
        self.assertEqual(created.status_code, 200)
        response = self.client.get(
            f"/chat/sessions/{self.session_id}/messages",
            headers=self.headers,
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["messages"]), 1)

        admin_login = self.client.post(
            "/auth/login",
            json={"email": "admin@retail.test", "password": "Admin123!"},
        )
        admin_headers = {
            "Authorization": f"Bearer {admin_login.json()['access_token']}"
        }
        admin_access = self.client.get(
            f"/chat/sessions/{self.session_id}/messages",
            headers=admin_headers,
        )
        self.assertEqual(admin_access.status_code, 404)

    def test_each_specialist_has_an_independent_endpoint(self):
        examples = {
            "order": "Where is my latest order?",
            "product": "Show me cotton shirts",
            "returns": "How do I return a product?",
            "loyalty": "How many rewards points do I have?",
            "policy": "What are the shipping options?",
        }
        for agent, question in examples.items():
            with self.subTest(agent=agent):
                response = self.client.post(
                    f"/agents/{agent}",
                    headers=self.headers,
                    json={"question": question},
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["agent"], agent)
                self.assertTrue(response.json()["answer"])

    def test_policy_agent_returns_retrieved_rag_sources(self):
        response = self.client.post(
            "/agents/policy",
            headers=self.headers,
            json={"question": "How long does standard shipping take?"},
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["sources"])
        self.assertEqual(payload["sources"][0]["title"], "Shipping")
        self.assertIn("3-5 business days", payload["context"])

    def test_policy_agent_supports_all_rag_models(self):
        from app.agents.policy_agent import run as run_policy_agent

        for model in ("semantic", "keyword", "hybrid"):
            with self.subTest(model=model), patch.dict(
                os.environ, {"POLICY_RAG_MODEL": model}
            ):
                result = run_policy_agent(
                    "How long does standard shipping take?", customer_id=1
                )
                self.assertTrue(result.sources)
                self.assertIn("3-5 business days", result.context)

    def test_chat_creates_a_session_when_id_is_omitted(self):
        response = self.client.post(
            "/chat",
            headers=self.headers,
            json={"message": "What payment methods can I use?"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["session_id"])
        sessions = self.client.get("/chat/sessions", headers=self.headers).json()["sessions"]
        self.assertIn(response.json()["session_id"], [item["session_id"] for item in sessions])

    def test_session_title_can_be_updated_by_its_owner(self):
        response = self.client.patch(
            f"/chat/sessions/{self.session_id}",
            headers=self.headers,
            json={"title": "Order status"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["title"], "Order status")

        admin_login = self.client.post(
            "/auth/login",
            json={"email": "admin@retail.test", "password": "Admin123!"},
        )
        admin_headers = {
            "Authorization": f"Bearer {admin_login.json()['access_token']}"
        }
        unauthorized = self.client.patch(
            f"/chat/sessions/{self.session_id}",
            headers=admin_headers,
            json={"title": "Not yours"},
        )
        self.assertEqual(unauthorized.status_code, 404)


if __name__ == "__main__":
    unittest.main()
