
import json
import os

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction


# ==========================================
# 1. 기본 설정
# ==========================================

# JSONL 파일이 저장된 폴더
INFORMATION_DIR = "information"

# ChromaDB 데이터 저장 폴더
CHROMA_DIR = "mychroma"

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

        # 공백과 줄바꿈 건너뛰기
        while position < len(text) and text[position].isspace():
            position += 1

        if position >= len(text):
            break

        # JSON 객체 읽기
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

                # 객체 형식 확인
                if not isinstance(data, dict):
                    print("잘못된 데이터 형식:", filename)
                    continue

                # 필수 항목 확인
                if "id" not in data or "page_content" not in data:
                    print("필수 항목 누락:", filename)
                    continue

                # 메타데이터 확인
                metadata = data.get("metadata", {})

                if not isinstance(metadata, dict):
                    print("메타데이터 형식 오류:", data["id"])
                    continue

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

        # 문서가 비어 있으면 건너뛰기
        if not text.strip():
            continue

        start = 0
        chunk_index = 0

        while start < len(text):

            end = start + CHUNK_SIZE

            # 문서 끝을 초과하지 않도록 조정
            if end >= len(text):
                end = len(text)

            else:
                # 가능하면 단어 중간에서 자르지 않도록
                # 마지막 공백 위치를 확인
                space_position = text.rfind(
                    " ",
                    start,
                    end
                )

                if space_position > start:
                    end = space_position

            chunk_text = text[start:end].strip()

            if chunk_text:

                # 기존 메타데이터 복사
                metadata = document["metadata"].copy()

                # 청크 정보 추가
                metadata["original_id"] = document["id"]
                metadata["chunk_index"] = chunk_index

                chunked_documents.append({

                    "id": f"{document['id']}_chunk_{chunk_index:03d}",

                    "page_content": chunk_text,

                    "metadata": metadata

                })

                chunk_index += 1

            # 다음 청크 시작 위치
            next_start = end - CHUNK_OVERLAP

            # 무한 반복 방지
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

    # 로컬에 데이터베이스 저장
    client = chromadb.PersistentClient(
        path=CHROMA_DIR
    )

    # 컬렉션 가져오기 또는 생성하기
    collection = client.get_or_create_collection(

        name=COLLECTION_NAME,

        embedding_function=embedding_function

    )

    # 이전에 저장된 데이터 삭제
    # 같은 코드를 다시 실행해도 이전 청크가 남지 않도록 함
    existing_data = collection.get()

    if existing_data["ids"]:

        collection.delete(
            ids=existing_data["ids"]
        )

    # ChromaDB에 저장할 데이터 분리
    ids = []
    texts = []
    metadatas = []

    for document in chunked_documents:

        ids.append(document["id"])

        texts.append(document["page_content"])

        metadatas.append(document["metadata"])

    # 데이터 저장
    if ids:

        collection.add(

            ids=ids,

            documents=texts,

            metadatas=metadatas

        )

    print("\n=============================")
    print("ChromaDB 저장 완료!")
    print("저장된 청크 개수:", collection.count())
    print("저장 위치:", CHROMA_DIR)
    print("=============================")


# ==========================================
# 7. 전체 실행
# ==========================================

if __name__ == "__main__":

    # 1단계: JSON 파일 읽기
    documents = load_jsonl_files()

    print("\n전체 원본 문서 개수:", len(documents))

    if not documents:
        print("읽어온 문서가 없습니다.")
        exit()

    # 2단계: 문서 청킹
    chunked_documents = split_documents(documents)

    if not chunked_documents:
        print("청킹된 문서가 없습니다.")
        exit()

    # 3단계: 임베딩 모델 준비
    embedding_function = create_embedding_function()

    # 4단계: ChromaDB 저장
    save_to_chromadb(
        chunked_documents,
        embedding_function
    )
