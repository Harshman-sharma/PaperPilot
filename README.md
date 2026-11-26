# PaperPilot

An AI-powered research paper assistant built using
Retrieval-Augmented Generation (RAG).

## Features

- Upload research papers in PDF format
- Extract and process document text
- Split documents into overlapping text chunks
- Generate embeddings using Hugging Face
- Perform semantic retrieval using FAISS
- Generate context-grounded answers using an LLM
- Display retrieved passages and page references
- Interactive Streamlit interface

## Technology Stack

- Python
- LangChain
- OpenAI API
- Hugging Face Sentence Transformers
- FAISS
- PyPDF
- Streamlit

## Architecture

PDF Upload
    ↓
Text Extraction
    ↓
Document Chunking
    ↓
Embedding Generation
    ↓
FAISS Vector Index
    ↓
Question Embedding and Retrieval
    ↓
LLM Answer Generation
    ↓
Answer with Supporting Passages

## Installation

1. Clone the repository.

   git clone https://github.com/YOUR_USERNAME/PaperPilot.git

2. Enter the project directory.

   cd PaperPilot

3. Create a virtual environment.

   python -m venv .venv

4. Activate the environment.

   Windows:
   .venv\Scripts\activate

   macOS/Linux:
   source .venv/bin/activate

5. Install dependencies.

   pip install -r requirements.txt

6. Create a .env file based on .env.example.

   Add your OpenAI API key to the .env file.

7. Run the application.

   streamlit run app.py

## Usage

1. Upload a research paper.
2. Click Process PDF.
3. Ask a question about the document.
4. Review the answer and supporting passages.

## Limitations

- Answers depend on the quality of the extracted PDF text.
- Scanned PDFs may require OCR preprocessing.
- Retrieval may miss relevant passages.
- LLM responses should be verified against the source paper.
- OpenAI API usage may incur charges.

## Future Improvements

- Support multiple documents
- Add conversation memory
- Add OCR for scanned documents
- Improve retrieval using hybrid search
- Add document-level evaluation
- Deploy the application online

## License

MIT
