import os

# Set your OpenAI API key here
os.environ["OPENAI_API_KEY"] = "your-openai-api-key-here"

# Import LangChain components
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

def main():
    print("🚀 Starting Simple RAG System...")

    # ==========================================
    # Step 1: Load Documents
    # ==========================================
    print("1. Loading document...")
    loader = TextLoader("sample_data.txt")
    documents = loader.load()
    print(f"   Loaded {len(documents)} document(s).")

    # ==========================================
    # Step 2: Split text into chunks
    # ==========================================
    # We split large text into smaller pieces (chunks) so they fit nicely into the LLM's context window
    print("2. Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,      # Max characters per chunk
        chunk_overlap=50     # Overlap between chunks to maintain context
    )
    chunks = text_splitter.split_documents(documents)
    print(f"   Created {len(chunks)} text chunks.")

    # ==========================================
    # Step 3 & 4: Convert chunks to embeddings & Store in ChromaDB
    # ==========================================
    # Embeddings turn our text into numbers. ChromaDB saves these numbers to search later.
    print("3 & 4. Creating embeddings and storing in ChromaDB...")
    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings)
    print("   Database ready!")

    # ==========================================
    # Step 5: Setup Retriever
    # ==========================================
    # A retriever finds the most relevant chunks based on a user's question
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 2} # Return the top 2 most relevant chunks
    )

    # ==========================================
    # Step 6: Generate Final Answer
    # ==========================================
    # Define our LLM
    print("6. Setting up the LLM and prompt...")
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

    # Define a prompt template telling the LLM to strictly use our provided context
    prompt = PromptTemplate.from_template("""
    You are a helpful assistant. Answer the user's question based ONLY on the following context.
    If the context doesn't contain the answer, say "I don't know based on the provided context."

    <context>
    {context}
    </context>

    Question: {input}
    """)

    # Combine the LLM, the prompt, and the retriever into a single workflow (chain)
    document_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, document_chain)

    # ==========================================
    # Run a Query
    # ==========================================
    query = "What is Retrieval-Augmented Generation?"
    print(f"\n❓ Question: {query}")
    print("🔄 Thinking...")
    
    # Use the chain to get the answer
    response = rag_chain.invoke({"input": query})

    print(f"\n✅ Answer: {response['answer']}")
    print("\n📚 Context chunks used to generate the answer:")
    for i, doc in enumerate(response['context'], 1):
        print(f"   [{i}] {doc.page_content.strip()}")

if __name__ == "__main__":
    main()
