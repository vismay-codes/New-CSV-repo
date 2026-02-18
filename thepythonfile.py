import streamlit as st
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Step 1 - Prompt Template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Answer clearly."),
    ("user", "Question: {question}")
])

# Step 2 - UI
st.title("LangChain + Ollama Demo (Gemma 2B)")

input_text = st.text_input("Ask your question:")

# Step 3 - Load Model
llm = Ollama(model="gemma:2b")

# Output parser
output_parser = StrOutputParser()

# Chain
chain = prompt | llm | output_parser

# Step 4 - Run
if input_text:
    response = chain.invoke({"question": input_text})
    st.write(response)
