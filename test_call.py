import anthropic

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment

message = client.messages.create(
    model="claude-haiku-5-5",
    max_tokens=1000,
    messages=[{"role": "user", "content": "In one sentence, what does a data analyst do?"}],
)

print("".join(b.text for b in message.content if b.type == "text"))
print(message.usage)
