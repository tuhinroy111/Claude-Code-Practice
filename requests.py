from client import client, model

def add_user_message(messages, text):
    user_message = {"role":"user", "content":text}
    messages.append(user_message)

def add_assistant_message(messages, text):
    assistant_message = {"role":"assistant", "content":text}
    messages.append(assistant_message)

def _chat_params(messages, system, effort):
    params = {
        "model": model,
        "max_tokens": 1000,
        "messages": messages,
        "output_config": { "effort": effort},
    }
    if system:
        params["system"] = system
    return params

def chat(messages, system=None, effort="low"):
    params = _chat_params(messages, system, effort)
    message = client.messages.create(**params)
    return "".join(block.text for block in message.content if block.type == "text")

#for streaming the answers instead of waiting for the whole answer to be generated
def chat_stream(messages, system=None, effort="low"):
    params = _chat_params(messages, system, effort)
    answer = []
    with client.messages.stream(**params) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)
            answer.append(text)
    return "".join(answer)

messages = []
system = """
    You are a patient math tutor.
    Do not directly answer a student's questions.
    Guide them to a solution step by step.
    """

#conversation (press Ctrl+C to stop)
try:
    while True:
        user_input = input("> ")
        add_user_message(messages, user_input)
        print("------Start of Answer-------")
        answer = chat_stream(messages, system=system)
        add_assistant_message(messages, answer)
        print("\n------End of Answer-------")
except KeyboardInterrupt:
    print("\nStopped.")