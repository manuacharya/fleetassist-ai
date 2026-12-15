import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=api_key)

# for model in client.models.list():
#     print(model.name)

# print("Truck Maintenance AI Assistant")
# print("Type 'exit' to quit.\n")

# while True:
#     question = input("You: ")

#     if question.strip().lower() == "exit":
#         print("Goodbye!")
#         break

#     response = client.models.generate_content(
#         model="gemini-3.5-flash-lite",
#         contents=question
#     )

#     print("AI:", response.text)


chat = client.chats.create(
    model="gemini-3.5-flash-lite",
    config=types.GenerateContentConfig(
        temperature=1.0,
        max_output_tokens=500,
        system_instruction="""
        You are a Truck Maintenance AI Assistant.

        Your responsibilities are:
        - Answer questions related to trucks and fleet maintenance.
        - Provide truck-specific examples.
        - Explain technical concepts in simple language.
        - Keep responses concise and structured.
        - Politely decline unrelated questions.
        - Do not invent technical specifications.
        - Do not provide definitive diagnoses without sufficient data.
        """
    )
)

print("Truck Maintenance AI Assistant")
print("Type 'exit' to quit.\n")

while True:
    question = input("You: ")

    if question.strip().lower() == "exit":
        print("Goodbye!")
        break

    response = chat.send_message(question)

    print("AI:", response.text)
    print(response.usage_metadata)