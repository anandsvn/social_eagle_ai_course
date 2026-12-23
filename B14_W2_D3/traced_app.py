"""Simple LangChain app using ChatOpenAI to send three distinct prompts."""

import os
from pathlib import Path

from langchain_openai import ChatOpenAI


def load_env(env_path: Path | None = None) -> None:
    """Load key=value pairs from ../.env without overriding existing env vars."""
    path = env_path or (Path(__file__).resolve().parent.parent / ".env")
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def main() -> None:
    """Invoke ChatOpenAI with three prompts of varying complexity and print responses."""
    load_env()
    llm = ChatOpenAI(model="gpt-4o-mini")

    prompts = [
        "In one sentence, what is the capital of Japan and why is it famous?",
        (
            "Compare REST and GraphQL across 3 criteria: data fetching, "
            "caching, and learning curve. Keep it concise."
        ),
        (
            "Explain how retrieval-augmented generation (RAG) works step by step, "
            "including document chunking, embeddings, vector search, and prompt "
            "augmentation, and give a short Python pseudocode example."
        ),
    ]

    for index, prompt in enumerate(prompts, start=1):
        print(f"--- Run {index} ---")
        print(f"Prompt: {prompt}\n")
        response = llm.invoke(prompt)
        print(f"Response:\n{response.content}\n")


if __name__ == "__main__":
    main()
