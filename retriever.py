import os
import glob
import json
import torch
from sentence_transformers import SentenceTransformer, util

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

class KnowledgeBaseRetriever:
    def __init__(self, kb_folder="data/knowledge_base", cases_file="data/resolved_cases.json"):
        self.documents = []
        self.load_documents(kb_folder)
        self.load_resolved_cases(cases_file)
        
        # Load local embedding model
        self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.doc_texts = [d["text"] for d in self.documents]
        self.doc_embeddings = self.embedder.encode(self.doc_texts, convert_to_tensor=True)

    def load_documents(self, kb_folder):
        for filepath in glob.glob(os.path.join(kb_folder, "*.md")):
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
                filename = os.path.basename(filepath)
                doc_id = filename.split("_")[0].upper()
                self.documents.append({
                    "source_id": doc_id,
                    "filename": filename,
                    "text": content
                })

    def load_resolved_cases(self, cases_file):
        if os.path.exists(cases_file):
            with open(cases_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                for case in data.get("cases", []):
                    if case.get("status") == "superseded":
                        continue
                    text = f"Case {case['case_id']}: {case['title']}\nSymptoms: {', '.join(case['symptoms'])}\nResolution: {', '.join(case['resolution'])}"
                    self.documents.append({
                        "source_id": case["case_id"],
                        "filename": "resolved_cases.json",
                        "text": text
                    })

    def retrieve(self, query: str, top_k: int = 2):
        query_embedding = self.embedder.encode(query, convert_to_tensor=True)
        scores = util.cos_sim(query_embedding, self.doc_embeddings)[0]
        top_results = torch.topk(scores, k=top_k)
        
        results = []
        for score, idx in zip(top_results.values, top_results.indices):
            doc = self.documents[idx.item()]
            results.append({
                "source_id": doc["source_id"],
                "passage": doc["text"][:300] + "...",
                "full_text": doc["text"],
                "score": float(score)
            })
        return results