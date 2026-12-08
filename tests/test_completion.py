import sys
import types
import unittest
from unittest.mock import patch

import completion


class CompletionTests(unittest.TestCase):
    def test_build_messages_includes_language_request_and_code_context(self):
        messages = completion.build_messages(
            "Finish the function",
            "def add(a, b):",
            "Python",
        )

        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Programming language: Python", messages[1]["content"])
        self.assertIn("Finish the function", messages[1]["content"])
        self.assertIn("def add(a, b):", messages[1]["content"])

    def test_build_messages_accepts_code_without_separate_request(self):
        messages = completion.build_messages("", "print('hello')", "Python")
        self.assertIn("print('hello')", messages[-1]["content"])

    def test_empty_request_and_code_are_rejected(self):
        with self.assertRaises(ValueError):
            completion.build_messages(" ", "  ")

    def test_unknown_language_is_rejected(self):
        with self.assertRaises(ValueError):
            completion.build_messages("Finish this", language="Unknown")

    @patch("completion.load_model")
    def test_generation_uses_model_and_returns_decoded_suggestion(self, load_model):
        class FakeTensor:
            shape = (1, 2)

            def to(self, device):
                return self

            def __getitem__(self, key):
                return self

        class FakeTokenizer:
            eos_token_id = 0

            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                return "fake prompt"

            def __call__(self, prompt, **kwargs):
                return {"input_ids": FakeTensor()}

            def decode(self, tokens, **kwargs):
                return "print('completed')"

        class FakeModel:
            def get_input_embeddings(self):
                return types.SimpleNamespace(
                    weight=types.SimpleNamespace(device="cpu")
                )

            def generate(self, **kwargs):
                return FakeTensor()

        class InferenceMode:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

        fake_torch = types.ModuleType("torch")
        fake_torch.inference_mode = InferenceMode
        tokenizer = FakeTokenizer()
        load_model.return_value = (tokenizer, FakeModel())

        with patch.dict(sys.modules, {"torch": fake_torch}):
            result = completion.generate_completion(
                request="Finish this function",
                code_context="def greet():",
                language="Python",
            )

        self.assertEqual(result, "print('completed')")
        self.assertIn("def greet():", tokenizer.messages[1]["content"])
        load_model.assert_called_once()

    @patch("completion.load_model")
    def test_invalid_token_limit_does_not_load_model(self, load_model):
        with self.assertRaises(ValueError):
            completion.generate_completion("Write a function", max_new_tokens=0)
        load_model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
