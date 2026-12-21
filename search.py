
import os
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction


# ==========================================
# 1. 기본 설정
# ==========================================

# 현재 파일이 있는 프로젝트 폴더
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ChromaDB 저장 폴더
CHROMA_DIR = os.path.join(BASE_DIR, "mychroma")

# 컬렉션 이름
COLLECTION_NAME = "personal_information"

# 임베딩 모델
MODEL_NAME = "jhgan/ko-sroberta-multitask"

# 검색할 문서 개수
TOP_K = 3


# ==========================================
# 2. ChromaDB 연결
# ==========================================

def connect_chromadb():

    # 임베딩 모델 준비
    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name=MODEL_NAME
    )

    # ChromaDB 연결
    client = chromadb.PersistentClient(
        path=CHROMA_DIR
    )

    # 기존 컬렉션 가져오기
    # 컬렉션이 없으면 오류를 발생시킵니다.
    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function
    )

    # 데이터가 있는지 확인
    if collection.count() == 0:
        raise ValueError(
            "ChromaDB 컬렉션에 데이터가 없습니다. "
            "chromaDB_build.py를 실행해주세요."
        )

    return collection


# ==========================================
# 3. 유사도 검색
# ==========================================

def search_documents(collection, question):

    # 저장된 문서 개수 확인
    document_count = collection.count()

    if document_count == 0:
        return {
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]]
        }

    # 질문과 관련된 문서 검색
    results = collection.query(

        query_texts=[question],

        n_results=min(
            TOP_K,
            document_count
        )
    )

    return results


# ==========================================
# 4. 검색 결과 출력
# ==========================================

def print_search_results(results):

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    print("\n=============================")
    print("검색 결과")
    print("=============================")

    if not documents:
        print("관련 문서를 찾을 수 없습니다.")
        return

    for index, document in enumerate(documents):

        metadata = metadatas[index]
        distance = distances[index]

        print(f"\n[검색 결과 {index + 1}]")

        print("내용:", document)

        print("문서명:", metadata.get("문서명", ""))

        print("분류기준:", metadata.get("분류기준", ""))

        print("원본 파일:", metadata.get("source_file", ""))

        print("거리 점수:", round(distance, 4))


# ==========================================
# 5. 실행
# ==========================================

if __name__ == "__main__":

    # ChromaDB 연결
    collection = connect_chromadb()

    print("개인정보 RAG 검색 프로그램")
    print("종료하려면 exit를 입력하세요.")

    while True:

        question = input("\n질문을 입력하세요: ")

        if question.lower() == "exit":
            print("프로그램을 종료합니다.")
            break

        if not question.strip():
            print("질문을 입력해주세요.")
            continue

        # 유사도 검색
        results = search_documents(
            collection,
            question
        )

        # 검색 결과 출력
        print_search_results(results)
