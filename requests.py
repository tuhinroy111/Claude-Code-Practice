from client import client, model

def add_user_message(messages, text):
    user_message = {"role":"user", "content":text}
    messages.append(user_message)

def add_assistant_message(messages, text):
    assistant_message = {"role":"assistant", "content":text}
    messages.append(assistant_message)

def chat(messages):
    message = client.messages.create(
        model=model,
        max_tokens=1000,
        messages=messages,
    )
    return "".join(block.text for block in message.content if block.type == "text")

messages = []

#conversation (press Ctrl+C to stop)
try:
    while True:
        user_input = input("> ")
        add_user_message(messages, user_input)
        answer = chat(messages)
        add_assistant_message(messages, answer)
        print("------Start of Answer-------")
        print(answer)
        print("------End of Answer-------")
except KeyboardInterrupt:
    print("\nStopped.")