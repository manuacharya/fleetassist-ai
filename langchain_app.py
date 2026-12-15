# import os
# from dotenv import load_dotenv
# from langchain_google_genai import ChatGoogleGenerativeAI

# load_dotenv()

# llm = ChatGoogleGenerativeAI(
#     model="gemini-3.5-flash-lite",
#     api_key=os.getenv("GEMINI_API_KEY")
# )

# response = llm.invoke(
#     "Explain predictive maintenance in trucks in 30 words."
# )

# print(response.content)

import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    api_key=os.getenv("GEMINI_API_KEY")
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a truck maintenance expert. "
               "Provide concise answers and do not invent specifications."),
    ("human", "{question}")
])

chain = prompt | llm

response = chain.invoke({
    "question": "What is a diesel particulate filter?"
})

print(response.text)