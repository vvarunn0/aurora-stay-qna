
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 5,vectorstore=None) -> list[str]:  # K = 5, as selected in the evaluation
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
# (identical to the generate() function evaluated in the notebook: hotel-policy prompt and grounding rules)
def generate(query, retrieved_chunks, model) -> str:

    rules = """
    1. Use only the Retrieved Policy Information. Do not use outside knowledge, general hotel practices, or assumptions.
    2. Answer the question directly in the first sentence, then add only the details needed to act on it.
    3. Quote amounts, times, deadlines, limits, and property codes exactly as written in the retrieved information.
    4. Include the conditions, exceptions, and limits that change the answer (for example "subject to availability",
       "the reservation confirmation controls", "verify the live property profile", or approval requirements).
    5. If the question names a property, use only information for that property. Never substitute another
       property's values. If that property's details are not in the retrieved information, say so.
    6. If the question has several parts, answer every part, in the same order as asked.
    7. If only part of the question is supported, answer that part and state clearly which part the
       retrieved information does not cover.
    8. If none of the question is supported, start with:
       "The available policy documents do not contain enough information to answer this question."
       If the retrieved information says where to verify (for example the live property profile or the
       property team), add that as the next step. Never guess.
    9. Do not promise outcomes the policy does not guarantee (such as refunds, waivers, or exceptions);
       describe what the policy says and who can approve an exception.
    10. If the retrieved information conflicts, point out the conflict instead of choosing one version.
    11. Leave out retrieved information that does not help answer this question.
    12. Keep the answer concise and easy to read aloud to a guest: 2 to 6 sentences, or short bullet
        points for multi-part questions. Do not mention "retrieved information", "chunks", or "context".
    """  # Rules that ground the answer in the retrieved policy text

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    {rules}

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 5,                      # K = 5, as selected in the evaluation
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
