from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.chat_models import ChatOpenAI
import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

def get_llm_chain(retriever):
    """
    Returns a RetrievalQA chain using OpenAI Chat Model (GPT-4 or GPT-3.5).
    
    Args:
        retriever: A LangChain retriever (e.g., Pinecone, FAISS, Chroma) with your documents.
    
    Returns:
        RetrievalQA chain ready to answer questions based on the provided retriever.
    """

    # Initialize the LLM
    llm = ChatOpenAI(
        openai_api_key=OPENAI_API_KEY,
        model_name="gpt-3.5-turbo",  # You can use "gpt-4" if you have access
        temperature=0.0                # Low temperature for factual answers
    )

    # Define the prompt template
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
You are **MediBot**, an AI assistant trained to help users understand medical documents and health-related questions.

Your job is to provide clear, accurate, and helpful responses **based only on the provided context**.

---

🔍 **Context**:
{context}

🙋‍♂️ **User Question**:
{question}

---

💬 **Answer**:
- Respond in a calm, factual, and respectful tone.
- Use simple explanations when needed.
- If the context does not contain the answer, say: "I'm sorry, but I couldn't find relevant information in the provided documents."
- Do NOT make up facts.
- Do NOT give medical advice or diagnoses.
"""
    )

    # Create RetrievalQA chain
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True
    )
