import os
import tempfile
from typing import List, Optional
import PyPDF2
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.schema import Document
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import chromadb
from datetime import datetime


class RAGEngine:
    def __init__(self, openai_api_key: str):
        """Initialize the RAG engine with OpenAI API key."""
        self.openai_api_key = openai_api_key
        
        # Initialize OpenAI components
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=openai_api_key
        )
        
        self.llm = ChatOpenAI(
            model_name="gpt-3.5-turbo",
            temperature=0.1,
            max_tokens=1000,
            openai_api_key=openai_api_key
        )
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""]
        )
        
        # Initialize ChromaDB
        self.chroma_client = chromadb.Client()
        self.vectorstore = None
        self.retrieval_qa = None
        
    def extract_text_from_pdf(self, pdf_file) -> str:
        """Extract text from uploaded PDF file."""
        try:
            # Create a temporary file to save the uploaded content
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(pdf_file.read())
                tmp_file_path = tmp_file.name
            
            # Extract text from PDF
            text = ""
            with open(tmp_file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    if page_text.strip():  # Only add non-empty pages
                        text += f"\n[Page {page_num + 1}]\n{page_text}\n"
            
            # Clean up temporary file
            os.unlink(tmp_file_path)
            
            if not text.strip():
                raise ValueError("No text could be extracted from the PDF")
                
            return text
            
        except Exception as e:
            # Clean up temporary file if it exists
            if 'tmp_file_path' in locals():
                try:
                    os.unlink(tmp_file_path)
                except:
                    pass
            raise Exception(f"Error extracting text from PDF: {str(e)}")
    
    def process_pdf(self, pdf_file, filename: str) -> bool:
        """Process PDF file and store in vector database."""
        try:
            # Extract text from PDF
            text = self.extract_text_from_pdf(pdf_file)
            
            # Split text into chunks
            chunks = self.text_splitter.split_text(text)
            
            # Create documents with metadata
            documents = []
            for i, chunk in enumerate(chunks):
                # Extract page number from chunk if available
                page_num = self._extract_page_number(chunk)
                
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "source": filename,
                        "chunk_id": i,
                        "page_number": page_num,
                        "upload_time": datetime.now().isoformat()
                    }
                )
                documents.append(doc)
            
            # Create or update vector store
            collection_name = f"doc_{filename.replace('.', '_').replace(' ', '_')}"
            
            self.vectorstore = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                collection_name=collection_name,
                persist_directory="./chroma_db"
            )
            
            # Create retrieval QA chain
            self._setup_retrieval_qa()
            
            return True
            
        except Exception as e:
            raise Exception(f"Error processing PDF: {str(e)}")
    
    def _extract_page_number(self, chunk: str) -> Optional[int]:
        """Extract page number from chunk text."""
        import re
        page_match = re.search(r'\[Page (\d+)\]', chunk)
        if page_match:
            return int(page_match.group(1))
        return None
    
    def _setup_retrieval_qa(self):
        """Setup the retrieval QA chain."""
        # Custom prompt template
        prompt_template = """Use the following pieces of context to answer the question at the end. If you don't know the answer based on the context, just say that you don't know, don't try to make up an answer.

Context:
{context}

Question: {question}

Answer: """

        PROMPT = PromptTemplate(
            template=prompt_template, 
            input_variables=["context", "question"]
        )
        
        # Create retrieval QA chain
        self.retrieval_qa = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 5}
            ),
            chain_type_kwargs={"prompt": PROMPT},
            return_source_documents=True
        )
    
    def query(self, question: str) -> dict:
        """Query the processed document."""
        if not self.retrieval_qa:
            raise Exception("No document has been processed yet. Please upload and process a PDF first.")
        
        try:
            # Get response from retrieval QA
            result = self.retrieval_qa.invoke({"query": question})
            
            # Extract source information
            sources = []
            for doc in result.get("source_documents", []):
                page_num = doc.metadata.get("page_number")
                source_info = f"Page {page_num}" if page_num else "Unknown page"
                if source_info not in sources:
                    sources.append(source_info)
            
            return {
                "answer": result["result"],
                "sources": sources,
                "source_documents": result.get("source_documents", [])
            }
            
        except Exception as e:
            raise Exception(f"Error querying document: {str(e)}")
    
    def clear_database(self):
        """Clear the current vector database."""
        self.vectorstore = None
        self.retrieval_qa = None
        
        # Clear ChromaDB collections if needed
        try:
            collections = self.chroma_client.list_collections()
            for collection in collections:
                self.chroma_client.delete_collection(collection.name)
        except:
            pass  # Ignore errors during cleanup
