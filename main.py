import streamlit as st
import os
from dotenv import load_dotenv
from rag_engine import RAGEngine
from mm_rag_engine import MultimodalRAGEngine

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="RAG PDF Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

def main():
    st.title("📚 RAG PDF Assistant")
    st.markdown("Upload a PDF document and ask questions about its content!")
    
    # Initialize session state
    if "rag_engine" not in st.session_state:
        st.session_state.rag_engine = None
    if "document_processed" not in st.session_state:
        st.session_state.document_processed = False
    if "current_filename" not in st.session_state:
        st.session_state.current_filename = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "engine_mode" not in st.session_state:
        st.session_state.engine_mode = "Multimodal"  # Multimodal | Text-only

    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Engine mode
        engine_mode = st.radio(
            "Engine Mode",
            options=["Multimodal", "Text-only"],
            index=0,
            help="Choose Multimodal to index text + images; Text-only uses classic RAG"
        )
        if engine_mode != st.session_state.engine_mode:
            st.session_state.engine_mode = engine_mode
            st.session_state.rag_engine = None
            st.session_state.document_processed = False
            st.session_state.current_filename = None
            st.session_state.chat_history = []

        # OpenAI API Key input
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            value=os.getenv("OPENAI_API_KEY", ""),
            help="Enter your OpenAI API key"
        )
        
        if api_key:
            try:
                if st.session_state.rag_engine is None:
                    if st.session_state.engine_mode == "Multimodal":
                        st.session_state.rag_engine = MultimodalRAGEngine(api_key)
                        st.success("✅ Multimodal RAG Engine initialized!")
                    else:
                        st.session_state.rag_engine = RAGEngine(api_key)
                        st.success("✅ Text-only RAG Engine initialized!")
            except Exception as e:
                st.error(f"❌ Error initializing RAG Engine: {str(e)}")
                st.session_state.rag_engine = None
        
        st.divider()
        
        # Clear session button
        if st.button("🗑️ Clear Session", help="Clear all data and start fresh"):
            st.session_state.rag_engine = None
            st.session_state.document_processed = False
            st.session_state.current_filename = None
            st.session_state.chat_history = []
            st.rerun()

    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📄 Document & Image Upload")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type="pdf",
            help="Upload a PDF document to analyze"
        )
        # Optional image upload for multimodal mode
        image_files = None
        if st.session_state.engine_mode == "Multimodal":
            image_files = st.file_uploader(
                "(Optional) Add images (PNG/JPG) to enrich context",
                type=["png", "jpg", "jpeg"],
                accept_multiple_files=True,
                help="Images like figures, charts, screenshots"
            )
        
        if uploaded_file is not None and st.session_state.rag_engine is not None:
            # Display file info
            st.info(f"📁 **File:** {uploaded_file.name}")
            st.info(f"📊 **Size:** {uploaded_file.size / 1024:.1f} KB")
            
            # Process document button
            if st.button("🔄 Process Document", type="primary"):
                try:
                    with st.spinner("Processing PDF... This may take a moment."):
                        # Reset file pointer
                        uploaded_file.seek(0)
                        
                        # Process the PDF (multimodal or text-only engine share the same method name)
                        success = st.session_state.rag_engine.process_pdf(
                            uploaded_file,
                            uploaded_file.name,
                        )
                        
                        if success:
                            st.session_state.document_processed = True
                            st.session_state.current_filename = uploaded_file.name
                            st.success("✅ Document processed successfully!")
                            st.balloons()
                        else:
                            st.error("❌ Failed to process document")
                            
                except Exception as e:
                    st.error(f"❌ Error processing document: {str(e)}")
                    st.session_state.document_processed = False
        
        # Optional: process standalone images (Multimodal mode)
        if st.session_state.engine_mode == "Multimodal" and image_files and st.session_state.rag_engine is not None:
            if st.button("🖼️ Process Images"):
                try:
                    with st.spinner("Indexing images..."):
                        img_payload = [(f.getvalue(), f.name) for f in image_files]
                        success = st.session_state.rag_engine.process_images(img_payload)
                        if success:
                            st.session_state.document_processed = True
                            st.session_state.current_filename = (st.session_state.current_filename or "images batch")
                            st.success("✅ Images processed successfully!")
                except Exception as e:
                    st.error(f"❌ Error processing images: {str(e)}")

        elif uploaded_file is not None and st.session_state.rag_engine is None:
            st.warning("⚠️ Please enter your OpenAI API key first!")
    
    with col2:
        st.header("💬 Ask Questions")
        
        if st.session_state.document_processed:
            st.success(f"📖 Context ready: **{st.session_state.current_filename}** ({st.session_state.engine_mode})")
            
            # Question input
            question = st.text_input(
                "Ask a question about the document:",
                placeholder="What is this document about?",
                help="Type your question and press Enter or click Submit"
            )
            
            # Submit button
            if st.button("🚀 Submit Question", type="primary") and question.strip():
                try:
                    with st.spinner("Searching for answer..."):
                        result = st.session_state.rag_engine.query(question)
                        
                        # Add to chat history
                        st.session_state.chat_history.append({
                            "question": question,
                            "answer": result["answer"],
                            "sources": result["sources"]
                        })
                        
                        # Clear the input by rerunning
                        st.rerun()
                        
                except Exception as e:
                    st.error(f"❌ Error getting answer: {str(e)}")
        else:
            st.info("📋 Please upload and process a PDF document first.")
    
    # Chat history display
    if st.session_state.chat_history:
        st.header("📚 Conversation History")
        
        for i, chat in enumerate(reversed(st.session_state.chat_history)):
            with st.expander(f"❓ {chat['question'][:60]}{'...' if len(chat['question']) > 60 else ''}", expanded=(i == 0)):
                st.markdown("**Question:**")
                st.markdown(chat['question'])
                
                st.markdown("**Answer:**")
                st.markdown(chat['answer'])
                
                if chat['sources']:
                    st.markdown("**Sources:**")
                    sources_text = " • ".join(chat['sources'])
                    st.markdown(f"📖 {sources_text}")
                
                st.divider()

    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666;'>
            <small>RAG PDF Assistant - Built with Streamlit, LangChain, ChromaDB, and OpenAI</small>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
