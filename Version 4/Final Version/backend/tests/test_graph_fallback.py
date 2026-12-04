import os
import unittest
from unittest.mock import patch

import httpx

from app.graph import _complete_response, _intent_agent, _local_answer


class OpenAIFallbackTests(unittest.TestCase):
    def test_order_fallback_is_a_customer_facing_answer(self):
        context = "Order #1: status shipped, placed 2026-12-03, total $21.37."
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            answer, mode = _complete_response(
                "Where is order #1?",
                context,
                "Answer using only verified context.",
            )

        self.assertEqual(mode, "local-demo")
        self.assertIn("Your order #1 is shipped", answer)
        self.assertIn("total was $21.37", answer)

    def test_common_product_question_routes_to_product_agent(self):
        result = _intent_agent({"question": "Do you have wireless headphones?"})
        self.assertEqual(result["intent"], "product")

    def test_product_and_policy_contexts_are_readable(self):
        product_answer = _local_answer(
            "Catalog matches: Wireless Headphones (Electronics) $29.99, 12 in stock; "
            "Bluetooth Speaker (Electronics) $19.99, 5 in stock"
        )
        policy_answer = _local_answer("Policy: Shipping. Orders ship within 3-5 business days.")

        self.assertIn("- Wireless Headphones (Electronics) $29.99, 12 in stock", product_answer)
        self.assertIn("- Bluetooth Speaker", product_answer)
        self.assertIn("According to the relevant store policy", policy_answer)
        self.assertIn("Orders ship within 3-5 business days.", policy_answer)

    def test_rate_limit_returns_explicit_local_answer(self):
        request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        rate_limited_response = httpx.Response(429, request=request)
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}),
            patch("app.graph.httpx.post", return_value=rate_limited_response),
        ):
            answer, mode = _complete_response(
                "Where is my order?",
                "Order #1: status shipped, placed 2026-12-03, total $21.37.",
                "Answer using only verified context.",
            )

        self.assertEqual(mode, "local-demo-fallback")
        self.assertIn("Your order #1 is shipped", answer)
        self.assertIn("HTTP 429", answer)


if __name__ == "__main__":
    unittest.main()
