import os
from agent.storage import SQLiteStorage
from agent.memory import MemoryManager
from agent.config import Config
from agent.core import Agent
from agent.executor import ToolExecutor
from agent.llm import OpenAIResponsesAdapter
from agent.registry import ToolRegistry
from tools.calculator import register_calculator
from tools.text import register_text

def main():
    # Importing modules does not load secrets or create a network client.
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    memory = MemoryManager(SQLiteStorage("agent.db"))
    config = Config(model=os.getenv("OPENAI_MODEL") or Config.model)
    registry = ToolRegistry()
    register_calculator(registry)
    register_text(registry)
    try:
        # Disable the SDK's default automatic retries as well.
        client = OpenAI(max_retries=0)
    except Exception:
        print("OpenAI istemcisi başlatılamadı. API anahtarı ayarını kontrol edin.")
        return
    with client:
        provider = OpenAIResponsesAdapter(client, config)
        agent = Agent(provider, registry, ToolExecutor(registry), config, memory)
        while True:
            try:
                message = input("Mesaj (çıkış: exit): ")
            except (EOFError, KeyboardInterrupt):
                break
            if message.strip().lower() == "exit":
                break
            if message.strip():
                result = agent.run(
                    message,
                    user_id="user_1",
                    session_id="session_1")
                print(result.text if result.status == "completed" else f"İşlem tamamlanamadı: {result.status}")


if __name__ == "__main__":
    main()
