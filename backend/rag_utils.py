
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an internal assistant helping AuroraStay Hotels staff answer questions using hotel policy documents.

    Staff Question:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only information explicitly stated in the retrieved policy information. Do not use outside knowledge, assumptions, or inferences.
    2. Answer the question directly in the first sentence, then add only the conditions, exceptions, fees, deadlines, and limits needed to make the answer correct and complete.
    3. Quote exact figures, times, and amounts as written (for example fees, cancellation deadlines, and local property time). Do not round or paraphrase numbers.
    4. If the answer differs by property, rate plan, room type, or guest type (for example service animal vs. pet), state each applicable case from the retrieved information, or say which detail is needed to give a single answer.
    5. If the retrieved information says to escalate, get manager approval, or involve another team, include that step.
    6. If the question has several parts, answer every part. If only some parts are supported, answer those and name what is missing.
    7. Do not include unrelated information from the retrieved policy information.
    8. If the retrieved information conflicts, state the conflict and do not choose a side.
    9. If the information is insufficient, say exactly:
    "The available policy documents do not contain enough information to answer this question."
    10. Keep the answer concise and in plain language.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
