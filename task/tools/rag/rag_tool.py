import json
from typing import Any

import faiss
import numpy as np
from aidial_client import AsyncDial
from aidial_sdk.chat_completion import Message, Role
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from task.tools.base import BaseTool
from task.tools.models import ToolCallParams
from task.tools.rag.document_cache import DocumentCache
from task.utils.dial_file_conent_extractor import DialFileContentExtractor

_SYSTEM_PROMPT = """
You are a precise document question-answering assistant. Your task is to answer the user's question based ONLY on the provided document context.

Rules:
1. Answer ONLY based on the provided context. If the context doesn't contain enough information, say so clearly.
2. Be concise and direct in your answers.
3. If the context contains relevant data, quote or reference specific parts to support your answer.
4. Do not make up information that is not in the provided context.
"""


class RagTool(BaseTool):
    """
    Performs semantic search on documents to find and answer questions based on relevant content.
    Supports: PDF, TXT, CSV, HTML.
    """

    def __init__(self, endpoint: str, deployment_name: str, document_cache: DocumentCache):
        self.endpoint = endpoint
        self.deployment_name = deployment_name
        self.document_cache = document_cache
        self.model = SentenceTransformer(
            model_name_or_path='all-MiniLM-L6-v2',
            device='cpu'
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    @property
    def show_in_stage(self) -> bool:
        return False

    @property
    def name(self) -> str:
        return "rag_search"

    @property
    def description(self) -> str:
        return (
            "Performs semantic search (RAG) on attached documents to find and answer questions based on relevant content. "
            "Supports PDF, TXT, CSV, HTML files. Use this tool when the user asks a question about an attached document "
            "and you need to find specific information. This tool is more efficient than file_content_extraction for "
            "large documents because it searches for relevant chunks instead of reading the entire file page by page. "
            "Prefer this tool over file_content_extraction when the document is large or when you need a specific answer."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": "The search query or question to search for in the document"
                },
                "file_url": {
                    "type": "string",
                    "description": "The URL of the file to search in."
                }
            },
            "required": ["request", "file_url"]
        }

    async def _execute(self, tool_call_params: ToolCallParams) -> str | Message:
        arguments = json.loads(tool_call_params.tool_call.function.arguments)
        request = arguments["request"]
        file_url = arguments["file_url"]
        stage = tool_call_params.stage

        stage.append_content("## Request arguments: \n")
        stage.append_content(f"**Request**: {request}\n\r")
        stage.append_content(f"**File URL**: {file_url}\n\r")

        cache_document_key = f"{tool_call_params.conversation_id}:{file_url}"
        cached_data = self.document_cache.get(cache_document_key)

        if cached_data:
            index, chunks = cached_data
        else:
            extractor = DialFileContentExtractor(self.endpoint, tool_call_params.api_key)
            text_content = extractor.extract_text(file_url)

            if not text_content:
                stage.append_content("Error: File content not found.\n\r")
                return "Error: File content not found."

            chunks = self.text_splitter.split_text(text_content)
            embeddings = self.model.encode(chunks)
            index = faiss.IndexFlatL2(384)
            index.add(np.array(embeddings, dtype='float32'))
            self.document_cache.set(cache_document_key, index, chunks)

        query_embedding = np.array([self.model.encode(request)], dtype='float32')
        distances, indices = index.search(query_embedding, k=3)

        retrieved_chunks = [chunks[idx] for idx in indices[0] if idx < len(chunks)]

        augmented_prompt = self.__augmentation(request, retrieved_chunks)

        stage.append_content("## RAG Request: \n")
        stage.append_content(f"```text\n\r{augmented_prompt}\n\r```\n\r")
        stage.append_content("## Response: \n")

        client = AsyncDial(base_url=self.endpoint, api_key=tool_call_params.api_key)
        chunks_stream = await client.chat.completions.create(
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": augmented_prompt}
            ],
            stream=True,
            deployment_name=self.deployment_name,
            api_version="2025-01-01-preview"
        )

        collected_content = ""
        async for chunk in chunks_stream:
            if chunk.choices:
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    stage.append_content(delta.content)
                    collected_content += delta.content

        return collected_content

    def __augmentation(self, request: str, chunks: list[str]) -> str:
        context = "\n\n---\n\n".join(chunks)
        return f"""Based on the following document context, answer the question.

Context:
{context}

Question: {request}

Answer:"""
