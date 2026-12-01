API_KEY = ""  # Fill in your API key.
BASE_URL = ""  # Fill in your provider's OpenAI-compatible endpoint.
DEFAULT_MODEL = ""  # Fill in your default model.
TEMPERATURE = 0.7


class LLMConfigError(ValueError):
    """Required model connection settings are missing."""


def make_request(model):
    """Create a request function that opens one client on first use."""
    client = None

    def ask(prompt):
        nonlocal client
        if client is None and (not API_KEY.strip() or not BASE_URL.strip()):
            raise LLMConfigError("Fill in API_KEY and BASE_URL in llm_config.py.")

        from openai import OpenAI, OpenAIError

        try:
            if client is None:
                client = OpenAI(api_key=API_KEY.strip(), base_url=BASE_URL.strip())
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=TEMPERATURE,
                stream=False,
            )
        except OpenAIError as error:
            raise RuntimeError(f"Model request failed ({type(error).__name__}).") from error
        return response.choices[0].message.content

    return ask
