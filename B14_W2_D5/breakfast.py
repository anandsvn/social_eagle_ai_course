"""Ask LangChain for 5 healthy breakfast ideas."""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


def load_env() -> None:
    """Load API keys from the course root .env file and configure LangSmith."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(dotenv_path=env_path)

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "your-openai-api-key-here":
        print(
            f"Error: OPENAI_API_KEY is missing or still a placeholder.\n"
            f"Please add your OpenAI API key to: {env_path}",
            file=sys.stderr,
        )
        sys.exit(1)

    langsmith_key = (
        os.getenv("LANGSMITH_API_KEY", "").strip()
        or os.getenv("LANGCHAIN_API_KEY", "").strip()
    )
    if langsmith_key:
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        os.environ.setdefault("LANGSMITH_PROJECT", "basic-genai-langchain")


def main() -> None:
    load_env()

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
    print("LangChain + OpenAI (type 'exit' or 'quit' to stop)\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        reply = llm.invoke(question)
        print(f"\n{reply.text}\n")  # Change to reply.content to print only the text


if __name__ == "__main__":
    main()
