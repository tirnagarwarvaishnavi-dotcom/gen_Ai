import os
import streamlit as st
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chains import LLMChain

# Define prompt
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are an AI assistant."),
        ("user", "Question: {question}")
    ]
)

st.title("LangChain Demo")

# User input
input_text = st.text_input("Ask a question:")

# Initialize LLM
llm = Ollama(model="gemma2:2b")

# Output parser
output_parser = StrOutputParser()

# Create chain
chain = LLMChain(prompt=prompt, llm=llm, output_parser=output_parser)

# Invoke and display
if input_text:
    st.write(chain.invoke({"question": input_text}))
