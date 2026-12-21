
import json
import os

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction


# ==========================================
# 1. 기본 설정
# ==========================================

# 현재 파이썬 파일이 위치한 프로젝트 폴더
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# JSONL 파일이 저장된 폴더
INFORMATION_DIR = os.path.join(BASE_DIR, "information")

# ChromaDB 데이터 저장 폴더
CHROMA_DIR = os.path.join(BASE_DIR, "mychroma")

# ChromaDB 컬렉션 이름
COLLECTION_NAME = "personal_information"

# 청킹 설정
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

# 한국어 임베딩 모델
MODEL_NAME = "jhgan/ko-sroberta-multitask"


# ==========================================
# 2. JSON 객체 읽기
# ==========================================

def parse_json_objects(text):

    decoder = json.JSONDecoder()

    documents = []
    position = 0

    while position < len(text):

        while position < len(text) and text[position].isspace():
            position += 1

        if position >= len(text):
            break

        data, end_position = decoder.raw_decode(
            text,
            position
        )

        if isinstance(data, list):
            documents.extend(data)

        elif isinstance(data, dict):
            documents.append(data)

        position = end_position

    return documents


# ==========================================
# 3. information 폴더의 JSON 파일 읽기
# ==========================================

def load_jsonl_files():

    documents = []

    if not os.path.isdir(INFORMATION_DIR):
        raise FileNotFoundError(
            f"information 폴더가 없습니다: {INFORMATION_DIR}"
        )

    for filename in os.listdir(INFORMATION_DIR):

        if not filename.endswith(".jsonl"):
            continue

        file_path = os.path.join(
            INFORMATION_DIR,
            filename
        )

        print(f"\n파일 읽는 중: {filename}")

        try:

            with open(
                file_path,
                "r",
                encoding="utf-8"
            ) as file:

                text = file.read()

            data_list = parse_json_objects(text)

            success_count = 0

            for data in data_list:

                if not isinstance(data, dict):
                    continue

                if "id" not in data or "page_content" not in data:
                    continue

                metadata = data.get("metadata", {})

                if not isinstance(metadata, dict):
                    continue

                metadata = metadata.copy()

                metadata.setdefault("source_file", filename)

                documents.append({
                    "id": str(data["id"]),
                    "page_content": str(data["page_content"]),
                    "metadata": metadata
                })

                success_count += 1

            print(f"읽기 성공: {success_count}개")

        except (json.JSONDecodeError, OSError) as e:

            print(f"파일 읽기 오류: {filename}")
            print(e)

    return documents


# ==========================================
# 4. 문서 청킹
# ==========================================

def split_documents(documents):

    chunked_documents = []

    for document in documents:

        text = document["page_content"]

        if not text.strip():
            continue

        start = 0
        chunk_index = 0

        while start < len(text):

            end = start + CHUNK_SIZE

            if end >= len(text):
                end = len(text)

            else:

                space_position = text.rfind(
                    " ",
                    start,
                    end
                )

                if space_position > start:
                    end = space_position

            chunk_text = text[start:end].strip()

            if chunk_text:

                metadata = document["metadata"].copy()

                metadata["original_id"] = document["id"]
                metadata["chunk_index"] = chunk_index

                chunked_documents.append({

                    "id": f"{document['id']}_chunk_{chunk_index:03d}",

                    "page_content": chunk_text,

                    "metadata": metadata

                })

                chunk_index += 1

            next_start = end - CHUNK_OVERLAP

            if next_start <= start:
                next_start = end

            start = next_start

    print("\n=============================")
    print("문서 청킹 완료")
    print("원본 문서 개수:", len(documents))
    print("청크 문서 개수:", len(chunked_documents))
    print("=============================")

    return chunked_documents


# ==========================================
# 5. 임베딩 모델 생성
# ==========================================

def create_embedding_function():

    print("\n임베딩 모델 불러오는 중...")

    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name=MODEL_NAME
    )

    print("임베딩 모델 준비 완료!")

    return embedding_function


# ==========================================
# 6. ChromaDB 저장
# ==========================================

def save_to_chromadb(chunked_documents, embedding_function):

    print("\nChromaDB 연결 중...")

    # ChromaDB 연결
    client = chromadb.PersistentClient(
        path=CHROMA_DIR
    )

    # 컬렉션 가져오기 또는 생성하기
    collection = client.get_or_create_collection(

        name=COLLECTION_NAME,

        embedding_function=embedding_function

    )

    # 기존 데이터 삭제
    existing_data = collection.get()

    if existing_data["ids"]:

        collection.delete(
            ids=existing_data["ids"]
        )

    # 데이터 분리
    ids = []
    texts = []
    metadatas = []

    for document in chunked_documents:

        ids.append(document["id"])
        texts.append(document["page_content"])
        metadatas.append(document["metadata"])

    # ChromaDB 저장
    if ids:

        collection.add(

            ids=ids,

            documents=texts,

            metadatas=metadatas

        )

    print("\n=============================")
    print("ChromaDB 저장 완료!")
    print("컬렉션 이름:", COLLECTION_NAME)
    print("저장된 청크 개수:", collection.count())
    print("저장 위치:", CHROMA_DIR)
    print("=============================")

    return collection


# ==========================================
# 7. 전체 실행
# ==========================================

def build_database():

    # 1단계: JSONL 파일 읽기
    documents = load_jsonl_files()

    print("\n전체 원본 문서 개수:", len(documents))

    if not documents:
        raise ValueError("읽어온 문서가 없습니다.")

    # 2단계: 문서 청킹
    chunked_documents = split_documents(documents)

    if not chunked_documents:
        raise ValueError("청킹된 문서가 없습니다.")

    # 3단계: 임베딩 모델 준비
    embedding_function = create_embedding_function()

    # 4단계: ChromaDB 저장
    collection = save_to_chromadb(
        chunked_documents,
        embedding_function
    )

    return collection


# ==========================================
# 8. 직접 실행
# ==========================================

if __name__ == "__main__":

    build_database()
