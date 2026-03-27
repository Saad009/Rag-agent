import ollama

MODEL_NAME = "deepseek-r1:1.5b"

def generate(prompt: str) -> str:
    try:
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {"role": "user", "content": prompt}
            ],
            options={
                "num_ctx": 2048,
                "temperature": 0.7
            }
        )
        return response["message"]["content"]
    except Exception as e:
        return f"Generation error: {str(e)}"
