import os
from openai import OpenAI


class OpenAILLM:
    def __init__(self, model: str = "gpt-4.1-mini"):
        api_key = os.environ.get("OPENAI_API_KEY")

        if not api_key:
            print("[OpenAILLM] WARNING: OPENAI_API_KEY is not set.")

        self.client = OpenAI(api_key=api_key, timeout=20.0)
        self.model = model
        self.system_prompt = (
            "You are a helpful voice assistant. "
            "Answer clearly in 1-2 short sentences."
        )

    def check_connection(self):
        return bool(os.environ.get("OPENAI_API_KEY"))

    def list_models(self):
        return [self.model]

    def chat_once(self, messages):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.4,
            max_tokens=300,
        )

        return response.choices[0].message.content or ""

    def chat(self, messages):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.4,
            max_tokens=300,
            stream=True,
            timeout=20,
        )

        for chunk in response:
            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            if delta and delta.content:
                yield delta.content