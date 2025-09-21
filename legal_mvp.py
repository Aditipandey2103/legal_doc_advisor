import streamlit as st
from PIL import Image
import pytesseract
import os
import platform
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Optional imports
try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

try:
    import nltk
    nltk.download('punkt')
    from nltk.tokenize import sent_tokenize
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

try:
    from google import genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

try:
    from pdf2image import convert_from_bytes
    PDF2IMAGE_AVAILABLE = True
except ImportError:
    PDF2IMAGE_AVAILABLE = False

# -------------------------
# CONFIGURATION
# -------------------------
PROJECT_ID = "legal-advisor-472807"
LOCATION = "us-central1"
VERTEX_MODEL = "text-bison@001"

# Credentials path (set in Streamlit secrets or environment variable)
# Path to your Google Cloud service account JSON
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = r"C:\Users\Aditi Pandey\Downloads\legal-advisor-472807-2d65ac911dab.json"

# Tesseract path for Windows
if platform.system() == "Windows":
    TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

# Poppler path for pdf2image (optional)
POPLER_PATH = r"C:\Users\Aditi Pandey\Downloads\Release-25.07.0-0\poppler-25.07.0\Library\bin"

# -------------------------
# Helper functions
# -------------------------

def extract_text_from_pdf(file_bytes):
    """Try extracting text directly from PDF using PyMuPDF, fallback to OCR if needed."""
    text = ""
    if PYMUPDF_AVAILABLE:
        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
            for page in doc:
                page_text = page.get_text()
                if page_text.strip():
                    text += page_text + "\n"
            if text.strip():
                return text
        except Exception as e:
            st.warning(f"PyMuPDF extraction failed: {e}")

    # Fallback: OCR each page as image
    if not PDF2IMAGE_AVAILABLE:
        st.error("Install pdf2image for PDF OCR fallback: pip install pdf2image")
        return ""

    try:
        pages = convert_from_bytes(file_bytes, poppler_path=POPLER_PATH)
        for page in pages:
            text += pytesseract.image_to_string(page) + "\n"
    except Exception as e:
        st.error(f"PDF OCR failed: {e}")
    return text

def chunk_text_by_sentences(text, max_chunk_size=500):
    """Chunk text by sentences to keep semantic coherence."""
    if not NLTK_AVAILABLE:
        # Fallback: simple fixed-size chunking
        return [text[i:i+max_chunk_size] for i in range(0, len(text), max_chunk_size)]

    sentences = sent_tokenize(text)
    chunks = []
    current_chunk = ""
    for sent in sentences:
        if len(current_chunk) + len(sent) + 1 <= max_chunk_size:
            current_chunk += " " + sent if current_chunk else sent
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sent
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks

# -------------------------
# STREAMLIT APP
# -------------------------

st.title("⚖️ Legal Document Query Analyzer (Hackathon MVP)")

# Clear button to reset
if st.button("Clear uploaded file and text"):
    st.experimental_rerun()

uploaded_file = st.file_uploader("Upload a PDF or Image (PNG/JPG)", type=["pdf", "png", "jpg", "jpeg"])

document_text = ""

if uploaded_file:
    with st.spinner("Extracting text..."):
        try:
            if uploaded_file.type.startswith("image/"):
                img = Image.open(uploaded_file)
                document_text = pytesseract.image_to_string(img)

            elif uploaded_file.type == "application/pdf":
                document_text = extract_text_from_pdf(uploaded_file.read())

            else:
                document_text = "Unsupported file type."
        except Exception as e:
            st.error(f"OCR failed: {e}")
            document_text = ""

    st.subheader("📄 Extracted Text")
    st.text_area("Document Text", document_text, height=200)

# -------------------------
# QUERY INTERFACE
# -------------------------
if document_text.strip():
    query = st.text_input("Ask a question about this document (e.g., risks, good points, fair points):")

    if query:
        with st.spinner("Analyzing document..."):
            # Chunk the document by sentences
            chunks = chunk_text_by_sentences(document_text, max_chunk_size=500)

            if GENAI_AVAILABLE:
                try:
                    client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)

                    # Generate embeddings for chunks
                    chunk_embeddings = []
                    for c in chunks:
                        resp = client.models.generate_embeddings(model="textembedding-gecko@001", text=c)
                        emb = np.array(resp.embeddings)
                        chunk_embeddings.append(emb)

                    # Embedding for query
                    query_resp = client.models.generate_embeddings(model="textembedding-gecko@001", text=query)
                    query_emb = np.array(query_resp.embeddings)

                    # Compute similarity
                    similarities = [cosine_similarity([query_emb], [ce])[0][0] for ce in chunk_embeddings]

                    # Retrieve top 3 relevant chunks
                    top_indices = np.argsort(similarities)[::-1][:3]
                    relevant_text = "\n\n".join([chunks[i] for i in top_indices])

                    # Generate answer
                    prompt = (
                        f"Answer this query based on the extracted legal text:\n\n"
                        f"Query: {query}\n\n"
                        f"Relevant text:\n{relevant_text}\n\n"
                        f"Provide answer highlighting risks 🔴, good points 🟢, fair points ⚪ in plain English."
                    )
                    summary_resp = client.models.generate_content(model=VERTEX_MODEL, contents=prompt)
                    answer = summary_resp.text

                except Exception as e:
                    st.error(f"Analysis error: {e}")
                    answer = "Could not generate answer automatically. Here's the top relevant text:\n\n" + relevant_text

            else:
                answer = (
                    "Gen AI SDK not installed. Install with:\n\npip install google-genai\n\n"
                    "Fallback: Here's the first 500 chars of the document:\n\n" + document_text[:500]
                )

        st.subheader("📝 Analysis Result")
        st.markdown(answer)
