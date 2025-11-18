import streamlit as st
import PyPDF2
from sentence_transformers import SentenceTransformer
import faiss
import google.generativeai as genai  # Google Gemini API
import os

# Set up Google Gemini API key
genai.configure(api_key=st.secrets["GEMINI_API_KEY"])


# Load retriever model
retriever_model = SentenceTransformer('all-MiniLM-L6-v2')

# PDF Processing
def extract_text_from_pdf(pdf_path):
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        text = "\n".join([page.extract_text() for page in reader.pages if page.extract_text()])
    return text

# Text Chunking
def preprocess_text(text, chunk_size=512, overlap=100):
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i:i+chunk_size])
    return chunks

# FAISS Indexing
def create_faiss_index(chunks):
    embeddings = retriever_model.encode(chunks, convert_to_tensor=True, normalize_embeddings=True)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings.cpu().numpy())
    return index, chunks

# Query Retrieval
def retrieve_relevant_chunks(query, index, chunks, top_k=7):
    query_embedding = retriever_model.encode([query], convert_to_tensor=True, normalize_embeddings=True)
    _, indices = index.search(query_embedding.cpu().numpy(), top_k)
    return [chunks[i] for i in indices[0]]

# Generate response using Google Gemini API
def generate_response(query, retrieved_chunks):
    context = " ".join(retrieved_chunks)

    prompt = f"""
    You are an AI assistant that provides information to international students at Southern Methodist University (SMU).
    Answer the following question based on the given context. If the context does not contain enough information, provide 
    a helpful general answer related to the topic.

    Context: {context}

    Question: {query}

    Provide a well-structured, detailed, and human-like response:
    """

    try:
        model = genai.GenerativeModel("gemini-2.5-flash-live")
        response = model.generate_content(prompt)

        if response and response.candidates:
            return response.candidates[0].content.parts[0].text
        else:
            return "I'm sorry, but I couldn't generate a response. Try rephrasing your question."
    
    except Exception as e:
        return f"An error occurred while generating the response: {str(e)}"

# Load and process PDF
pdf_path = "ISSS SMU.pdf"
text = extract_text_from_pdf(pdf_path)
chunks = preprocess_text(text)
index, chunks = create_faiss_index(chunks)

# 🎨 **Custom UI Elements**
smu_logo_path = "smu_logo.png"  # Ensure this file exists
custom_page_icon = "custom_icon.ico"  # Ensure this is an ICO file

# **Set Page Config with Custom Icon**
st.set_page_config(page_title="SMU BOT - Chat", page_icon=custom_page_icon, layout="wide")

# **Custom Styles**
st.markdown(
    """
    <style>
    /* Global Styles */
    body {
        font-family: Arial, sans-serif;
        background-color: #F4F4F4;
    }

    /* SMU Mustang-Themed Title */
    .title {
        text-align: center;
        color:rgb(255, 68, 99);
        font-size: 42px;
        font-weight: bold;
        font-family: Arial, sans-serif;
        margin-bottom: 5px;
    }

    /* Subtitle */
    .subtitle {
        text-align: center;
        font-size: 18px;
        color: #ffffff;
        font-style: italic;
        margin-bottom: 30px;
    }

    /* Centered Logo */
    .center-logo {
        display: flex;
        justify-content: center;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# **Center SMU Logo with Proper Size**
st.markdown('<div class="center-logo">', unsafe_allow_html=True)
st.image(smu_logo_path, width=250, use_container_width=False)
st.markdown('</div>', unsafe_allow_html=True)

# **Title and Description**
st.markdown("<h1 class='title'>SMU BOT: Chat for International Students</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Bringing the Mustang spirit to international students – because even AI can gallop with style! 🐎</p>", unsafe_allow_html=True)

# **Initialize chat history**
if "messages" not in st.session_state:
    st.session_state.messages = []

# **Display chat history**
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# **User Input Field**
query = st.chat_input("Ask me anything about SMU International Student Services...")

if query:
    # Display user message in chat window
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Retrieve relevant chunks and generate response
    retrieved_chunks = retrieve_relevant_chunks(query, index, chunks)
    response = generate_response(query, retrieved_chunks)

    # Display bot response in chat window
    with st.chat_message("assistant"):
        st.markdown(response)

    # Store bot message in chat history
    st.session_state.messages.append({"role": "assistant", "content": response})


