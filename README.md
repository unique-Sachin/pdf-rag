# RAG PDF Assistant

A simple Retrieval-Augmented Generation (RAG) application that allows users to upload PDF files and ask questions about their content using OpenAI's language models and ChromaDB as the vector database.

## Features

- 📄 Upload PDF documents through a user-friendly Streamlit interface
- 🤖 Ask natural language questions about the document content
- 🔍 Intelligent text chunking and semantic search
- 📖 Source attribution with page numbers
- 💬 Conversation history tracking
- 🎯 Built with LangChain, ChromaDB, and OpenAI

## Technologies Used

- **Frontend**: Streamlit
- **Vector Database**: ChromaDB
- **Embeddings**: OpenAI text-embedding-3-small
- **LLM**: OpenAI GPT-3.5-turbo
- **Document Processing**: LangChain + PyPDF2
- **Environment Management**: python-dotenv

## Installation

1. Clone or download this repository
2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

3. Set up your OpenAI API key:
   - Copy `.env.example` to `.env`
   - Add your OpenAI API key to the `.env` file:
   ```
   OPENAI_API_KEY=your_actual_openai_api_key_here
   ```

## Usage

1. Start the Streamlit application:
```bash
streamlit run main.py
```

2. Open your web browser and navigate to the provided local URL (usually `http://localhost:8501`)

3. Enter your OpenAI API key in the sidebar (or set it in the `.env` file)

4. Upload a PDF document using the file uploader

5. Click "Process Document" to analyze and vectorize the content

6. Ask questions about the document in the question input field

7. View answers with source attribution and conversation history

## Project Structure

```
intro-to-rag/
├── main.py              # Streamlit frontend application
├── rag_engine.py        # Core RAG logic and processing
├── requirements.txt     # Python dependencies
├── .env.example        # Environment variables template
├── README.md           # This file
└── chroma_db/          # ChromaDB vector database (created automatically)
```

## How It Works

1. **PDF Processing**: The application extracts text from uploaded PDFs using PyPDF2
2. **Text Chunking**: Documents are split into manageable chunks with overlap for better context
3. **Vectorization**: Text chunks are converted to embeddings using OpenAI's embedding model
4. **Storage**: Embeddings are stored in ChromaDB for efficient similarity search
5. **Retrieval**: When a question is asked, relevant chunks are retrieved using semantic search
6. **Generation**: OpenAI's LLM generates answers based on the retrieved context

## Configuration

### Embedding Settings
- Model: `text-embedding-3-small`
- Chunk Size: 1000 characters
- Overlap: 200 characters

### LLM Settings
- Model: `gpt-3.5-turbo`
- Temperature: 0.1 (focused responses)
- Max Tokens: 1000

## Troubleshooting

### Common Issues

1. **API Key Issues**
   - Ensure your OpenAI API key is valid and has sufficient credits
   - Check that the key is properly set in the `.env` file or sidebar

2. **PDF Processing Issues**
   - Ensure the PDF contains extractable text (not just images)
   - Try with a different PDF if extraction fails

3. **Dependencies Issues**
   - Make sure all packages are installed: `pip install -r requirements.txt`
   - Use Python 3.8 or higher

### Error Messages

- "No text could be extracted from the PDF": The PDF might be image-based or corrupted
- "Import errors": Install missing dependencies with pip
- "API key not found": Set your OpenAI API key in the sidebar or `.env` file

## Limitations

- Single document processing at a time
- Local storage only (ChromaDB)
- Basic UI without advanced styling
- No user authentication or multi-user support

## Future Enhancements

- Multi-document support
- Chat history persistence
- Advanced UI customization
- Document management features
- Export functionality

## License

This project is for educational and testing purposes. Please ensure you comply with OpenAI's usage policies and terms of service.
