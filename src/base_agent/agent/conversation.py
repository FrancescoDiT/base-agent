from typing import Final, TypedDict

from openai.types.chat import ChatCompletionMessageParam

SYSTEM_PROMPT: Final = "You are a helpful assistant."


# The single chat history of the process, shared by reference with every state of the
# StateMachine. It is append-only and starts with the system prompt, so the prefix sent to the
# model is identical turn after turn and OpenAI's prompt cache (the KV cache) can reuse it.
class Conversation(TypedDict):
    messages: list[ChatCompletionMessageParam]


def new_conversation(system_prompt: str = SYSTEM_PROMPT) -> Conversation:
    return {"messages": [{"role": "system", "content": system_prompt}]}
