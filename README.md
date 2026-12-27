# College Study Assistant

A PDF-based study assistant built with Retrieval-Augmented Generation (RAG), Streamlit, and Groq.

## Features
- PDF upload and text processing
- RAG-based question answering
- Summary generation with batch resume
- MCQ generation and interactive quizzes
- Flashcard generation
- Flashcard revision tracker
- Search notes
- Download generated study materials

## Tech Stack
- Python
- Streamlit
- Groq API
- FAISS
- Sentence Transformers
- PyPDF

## How It Works
1. Upload a PDF.
2. Extract text and split it into chunks.
3. Generate embeddings and store them in a FAISS index.
4. Retrieve relevant chunks for a user's question.
5. Send the retrieved context to the language model to generate an answer.

## Local Setup

### 1. Install dependencies
pip install -r requirements.txt

### 2. Set your API key
Set the GROQ_API_KEY environment variable before running the app.

### 3. Run the application
streamlit run app.py

## Security
Never commit your Groq API key to GitHub.
