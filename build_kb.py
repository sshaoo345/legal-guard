import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import re
import docx
from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer

DOCS_DIR = "./docs"
DB_DIR = "./chroma_db"
COLLECTION_NAME = "consumer_law_kb"

def read_file_text(filepath: str) -> str:
    ext = os.path.splitext(filepath)[1].lower()
    text = ""
    if ext == ".docx":
        doc = docx.Document(filepath)
        text = "\n".join([p.text.strip() for p in doc.paragraphs if p.text.strip()])
    elif ext == ".pdf":
        reader = PdfReader(filepath)
        pages = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                t = re.sub(r'\n\s*[-—]?\s*\d+\s*[-—]?\s*\n', '\n', t)
                pages.append(t.strip())
        text = "\n".join(pages)
    else:
        print(f"提示: 跳过不支持的文件格式: {filepath}")
    return text

def split_by_article(text: str, law_name: str, category_name: str):
    pattern = r'(?=(?:^|\n)\s*第[一二三四五六七八九十百千零0-9]+条[\s ])'
    raw_chunks = re.split(pattern, text)
    
    structured_chunks = []
    for chunk in raw_chunks:
        chunk = chunk.strip()
        match = re.match(r'^(第[一二三四五六七八九十百千零0-9]+条)[\s ]+(.*)', chunk, re.DOTALL)
        if match:
            article_num = match.group(1)
            article_body = re.sub(r'\s+', ' ', match.group(2)).strip()
            formatted_text = f"【来源：《{law_name}》{article_num}】{article_body}"
            structured_chunks.append({
                "id": f"{law_name}_{article_num}",
                "text": formatted_text,
                "metadata": {
                    "law_name": law_name,
                    "article": article_num,
                    "category": category_name
                }
            })
    return structured_chunks

def main():
    print("[1/3] 正在加载中文向量模型 (BAAI/bge-small-zh-v1.5)...")
    embed_model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

    print("[2/3] 正在按领域子文件夹读取并切分法律文档...")
    all_chunks = []
    seen_ids = set()

    for category_name in os.listdir(DOCS_DIR):
        cat_path = os.path.join(DOCS_DIR, category_name)
        if not os.path.isdir(cat_path):
            print(f"提示: 跳过根目录下的未分类文件: {category_name}")
            continue

        for filename in os.listdir(cat_path):
            filepath = os.path.join(cat_path, filename)
            if not os.path.isfile(filepath):
                continue
            law_name = os.path.splitext(filename)[0]
            raw_text = read_file_text(filepath)
            if raw_text:
                chunks = split_by_article(raw_text, law_name, category_name)
                unique_chunks = []
                for c in chunks:
                    if c["id"] not in seen_ids:
                        seen_ids.add(c["id"])
                        unique_chunks.append(c)
                print(f"  - [{category_name}] 《{law_name}》: 提取 {len(unique_chunks)} 条法条")
                all_chunks.extend(unique_chunks)

    print(f"\n[3/3] 共提取 {len(all_chunks)} 条法条，正在写入本地 Chroma 向量库...")
    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(name=COLLECTION_NAME)

    texts = [c["text"] for c in all_chunks]
    ids = [c["id"] for c in all_chunks]
    metadatas = [c["metadata"] for c in all_chunks]
    
    embeddings = embed_model.encode(texts, normalize_embeddings=True).tolist()
    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )
    print(f"完成: 个人消费与日常维权法律知识库已更新并保存至 {DB_DIR}")

if __name__ == "__main__":
    main()