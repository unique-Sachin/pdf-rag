import os
import io
import base64
import tempfile
from datetime import datetime
from typing import List, Optional, Dict, Any, Tuple

import fitz  # PyMuPDF
from PIL import Image

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain.schema import Document


class MultimodalRAGEngine:
    """Multimodal RAG Engine that ingests PDFs (text + images) and images, stores embeddings in Chroma,
    and uses a vision-capable LLM (GPT-4o) to answer questions with both text and images as context."""

    def __init__(self, openai_api_key: str, persist_dir: str = "./chroma_db", uploads_dir: str = "./uploads"):
        self.openai_api_key = openai_api_key
        self.persist_dir = persist_dir
        self.uploads_dir = uploads_dir

        # Ensure uploads dir exists
        os.makedirs(self.uploads_dir, exist_ok=True)

        # Text embeddings for all textual representations (text, code, tables, image captions)
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=openai_api_key,
        )

        # Vision-capable chat model
        self.llm = ChatOpenAI(
            model_name="gpt-4o-mini",  # fast, vision-capable; adjust if needed
            temperature=0.1,
            max_tokens=1000,
            openai_api_key=openai_api_key,
        )

        # Splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1200,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""],
        )

        self.vectorstore = None
        self.collection_name = None

    # ---------- Utilities ----------
    @staticmethod
    def _pil_image_to_base64(img: Image.Image) -> str:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{b64}"

    @staticmethod
    def _save_image(img: Image.Image, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        img.save(path, format="PNG")

    @staticmethod
    def _detect_code_block(text: str) -> bool:
        return "```" in text or "\n    " in text  # naive heuristic

    # ---------- Ingestion ----------
    def process_pdf(self, pdf_file, filename: str, max_images: int = 50) -> bool:
        """Process a PDF: extract text and images, caption images, and index all content."""
        # Write uploaded PDF to a temp file so PyMuPDF can open it
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(pdf_file.read())
            tmp_path = tmp.name

        try:
            doc = fitz.open(tmp_path)
            text_chunks: List[Document] = []
            image_docs: List[Document] = []

            # Prepare upload subdir for this doc
            safe_name = filename.replace(" ", "_").replace(".", "_")
            doc_dir = os.path.join(self.uploads_dir, safe_name)
            os.makedirs(doc_dir, exist_ok=True)

            # Extract per-page text and images
            image_count = 0
            for page_index in range(len(doc)):
                page = doc[page_index]
                page_num = page_index + 1

                # Text
                page_text = page.get_text("text") or ""
                if page_text.strip():
                    # chunk it
                    chunks = self.text_splitter.split_text(f"[Page {page_num}]\n{page_text}")
                    for i, chunk in enumerate(chunks):
                        modality = "code" if self._detect_code_block(chunk) else "text"
                        text_chunks.append(
                            Document(
                                page_content=chunk,
                                metadata={
                                    "source": filename,
                                    "page_number": page_num,
                                    "chunk_id": f"p{page_num}_c{i}",
                                    "modality": modality,
                                    "upload_time": datetime.now().isoformat(),
                                },
                            )
                        )

                # Images
                if image_count >= max_images:
                    continue
                for img_index, img_info in enumerate(page.get_images(full=True)):
                    if image_count >= max_images:
                        break
                    xref = img_info[0]
                    try:
                        pix = fitz.Pixmap(doc, xref)
                        if pix.n >= 4:  # has alpha
                            pix = fitz.Pixmap(fitz.csRGB, pix)
                        pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    except Exception:
                        continue

                    image_rel_path = os.path.join(safe_name, f"page_{page_num}_img_{img_index}.png")
                    image_abs_path = os.path.join(doc_dir, f"page_{page_num}_img_{img_index}.png")
                    self._save_image(pil_img, image_abs_path)

                    # Generate caption using vision LLM
                    image_b64 = self._pil_image_to_base64(pil_img)
                    caption = self._generate_image_caption(image_b64, page_num)
                    caption_chunk = f"[Page {page_num} | Image]\n{caption}"

                    image_docs.append(
                        Document(
                            page_content=caption_chunk,
                            metadata={
                                "source": filename,
                                "page_number": page_num,
                                "image_path": image_rel_path,
                                "modality": "image",
                                "upload_time": datetime.now().isoformat(),
                            },
                        )
                    )
                    image_count += 1

            # Build vector store with combined docs
            all_docs = text_chunks + image_docs
            if not all_docs:
                raise ValueError("No content extracted from the PDF")

            self.collection_name = f"mm_doc_{safe_name}"
            self.vectorstore = Chroma.from_documents(
                documents=all_docs,
                embedding=self.embeddings,
                collection_name=self.collection_name,
                persist_directory=self.persist_dir,
            )
            return True
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    def process_images(self, images: List[Tuple[bytes, str]]) -> bool:
        """Process a list of images provided as (bytes, filename)."""
        docs: List[Document] = []
        safe_name = "uploaded_images"
        img_dir = os.path.join(self.uploads_dir, safe_name)
        os.makedirs(img_dir, exist_ok=True)

        for i, (img_bytes, name) in enumerate(images):
            pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            rel_path = os.path.join(safe_name, f"img_{i}_{name.replace(' ', '_')}".rsplit(".", 1)[0] + ".png")
            abs_path = os.path.join(img_dir, os.path.basename(rel_path))
            self._save_image(pil, abs_path)

            b64 = self._pil_image_to_base64(pil)
            caption = self._generate_image_caption(b64, None)
            docs.append(
                Document(
                    page_content=caption,
                    metadata={
                        "source": name,
                        "page_number": None,
                        "image_path": rel_path,
                        "modality": "image",
                        "upload_time": datetime.now().isoformat(),
                    },
                )
            )

        if not docs:
            raise ValueError("No images processed")

        self.collection_name = f"mm_images_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.vectorstore = Chroma.from_documents(
            documents=docs,
            embedding=self.embeddings,
            collection_name=self.collection_name,
            persist_directory=self.persist_dir,
        )
        return True

    # ---------- Captioning ----------
    def _generate_image_caption(self, image_b64: str, page_number: Optional[int]) -> str:
        """Use the vision model to produce a compact but informative caption with detected text, chart/table hints."""
        sys_prompt = (
            "You describe document images precisely. If it's a chart or table, summarize key axes/headers and any visible values."
            " If code appears, identify the language and purpose. Keep it under 120 words."
        )
        user_parts = [
            {"type": "text", "text": f"Provide a helpful caption for this image. Page: {page_number or 'N/A'}."},
            {"type": "image_url", "image_url": {"url": image_b64}},
        ]
        # Build LC messages with multimodal content
        from langchain.schema import SystemMessage, HumanMessage

        messages = [
            SystemMessage(content=sys_prompt),
            HumanMessage(content=user_parts),
        ]

        try:
            resp = self.llm.invoke(messages)
            return (resp.content or "").strip()
        except Exception:
            return "An image from the document (caption unavailable)."

    # ---------- Query ----------
    def query(self, question: str, k: int = 6) -> Dict[str, Any]:
        if not self.vectorstore:
            raise RuntimeError("No content has been indexed. Please process a PDF or images first.")

        retriever = self.vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": k})
        docs: List[Document] = retriever.get_relevant_documents(question)

        # Build a multimodal prompt: include text chunks verbatim and attach images where present
        from langchain.schema import SystemMessage, HumanMessage

        sys_prompt = (
            "You are a helpful assistant answering questions using the provided context snippets."
            " Use only the given context. If unsure, say you don't know."
        )

        # Collate textual context and prepare image attachments
        context_snippets: List[str] = []
        image_parts: List[Dict[str, Any]] = []
        sources: List[str] = []

        for d in docs:
            modality = d.metadata.get("modality")
            page = d.metadata.get("page_number")
            source = d.metadata.get("source")
            if modality == "image":
                rel = d.metadata.get("image_path")
                if rel:
                    abs_path = os.path.join(self.uploads_dir, rel)
                    if os.path.exists(abs_path):
                        try:
                            pil = Image.open(abs_path)
                            b64 = self._pil_image_to_base64(pil)
                            image_parts.append({"type": "image_url", "image_url": {"url": b64}})
                        except Exception:
                            pass
                # Include caption text as well
                context_snippets.append(d.page_content)
                sources.append(f"Image p{page or 'NA'} from {source}")
            else:
                # text/code/table treated as text
                context_snippets.append(d.page_content)
                if page:
                    sources.append(f"Page {page}")
                else:
                    sources.append(str(source))

        # Dedup sources
        sources = list(dict.fromkeys(sources))

        # Build messages
        messages = [SystemMessage(content=sys_prompt)]
        # Provide textual context
        if context_snippets:
            context_text = "\n\n".join(context_snippets[:8])  # cap to keep prompt size in check
            messages.append(HumanMessage(content=[{"type": "text", "text": f"Context:\n{context_text}"}]))
        
        # Add images as separate parts in the final user message along with the question
        user_content: List[Dict[str, Any]] = [{"type": "text", "text": f"Question: {question}"}]
        user_content.extend(image_parts[:4])  # cap images to avoid huge payloads
        messages.append(HumanMessage(content=user_content))

        resp = self.llm.invoke(messages)
        answer = (resp.content or "").strip()

        return {
            "answer": answer,
            "sources": sources,
            "source_documents": docs,
        }
