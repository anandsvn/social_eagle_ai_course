"""Basic GenAI application using LangChain, OpenAI, and LangSmith tracing."""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI


def load_env() -> bool:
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
        return True
    return False


def build_chain():
    """Create a simple LCEL chain: prompt -> OpenAI chat model -> string parser."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a helpful, concise AI assistant."),
            ("human", "{question}"),
        ]
    )
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    return prompt | llm | StrOutputParser()


def main() -> None:
    tracing_enabled = load_env()
    chain = build_chain()

    print("LangChain + OpenAI GenAI App (type 'exit' or 'quit' to stop)")
    if tracing_enabled:
        print(f"LangSmith tracing: ON (project: {os.environ['LANGSMITH_PROJECT']})\n")
    else:
        print("LangSmith tracing: OFF (set LANGSMITH_API_KEY in .env to enable)\n")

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

        response = chain.invoke(
            {"question": question},
            config={"run_name": "basic-genai-chat"},
        )
        print(f"\nAI: {response}\n")


if __name__ == "__main__":
    main()
