
import streamlit as st
import uuid
import json
from pathlib import Path

from rag_answer import connect_openai, ask_question
from search import connect_chromadb


# ==========================================
# 1. 기본 설정
# ==========================================

st.set_page_config(
    page_title="Personal RAG Chatbot",
    page_icon="🤖",
    layout="centered"
)

HISTORY_FILE = Path(__file__).parent / "chat_history.json"


# ==========================================
# 2. 대화 기록 저장 및 불러오기
# ==========================================

def load_chat_history():

    if not HISTORY_FILE.exists():
        return {}

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            history = json.load(file)

        return history if isinstance(history, dict) else {}

    except (json.JSONDecodeError, OSError):
        st.warning("대화 기록 파일을 읽을 수 없습니다.")
        return {}


def save_chat_history():

    temp_file = HISTORY_FILE.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(
            st.session_state.chat_history,
            file,
            ensure_ascii=False,
            indent=4
        )

    temp_file.replace(HISTORY_FILE)


# ==========================================
# 3. RAG 시스템 연결
# ==========================================

@st.cache_resource
def initialize_system():

    collection = connect_chromadb()
    client = connect_openai()

    return collection, client


try:
    collection, client = initialize_system()

except Exception as e:
    st.error(f"시스템 연결 오류: {e}")
    st.stop()


# ==========================================
# 4. 세션 상태 초기화
# ==========================================

if "chat_history" not in st.session_state:

    st.session_state.chat_history = load_chat_history()

if "current_chat_id" not in st.session_state:

    st.session_state.current_chat_id = None


# ==========================================
# 5. 새 대화 시작
# ==========================================

def create_new_chat():

    # 빈 대화는 기록에 저장하지 않음
    st.session_state.current_chat_id = None


# ==========================================
# 6. 대화 삭제
# ==========================================

def delete_chat(chat_id):

    if chat_id in st.session_state.chat_history:

        del st.session_state.chat_history[chat_id]

    if st.session_state.current_chat_id == chat_id:

        st.session_state.current_chat_id = None

    save_chat_history()


# ==========================================
# 7. 왼쪽 사이드바
# ==========================================

with st.sidebar:

    st.title("🤖 Personal RAG")

    # 새 대화 버튼
    if st.button(
        "＋ 새 대화",
        key="create_new_chat",
        use_container_width=True
    ):

        create_new_chat()
        st.rerun()

    st.divider()

    st.subheader("대화 기록")

    # 실제 질문이 존재하는 대화만 표시
    chat_items = [
        (chat_id, chat)
        for chat_id, chat in st.session_state.chat_history.items()
        if chat.get("messages")
    ]

    # 최근 대화가 위쪽에 표시
    chat_items.reverse()

    if not chat_items:

        st.caption("저장된 대화가 없습니다.")

    else:

        for chat_id, chat in chat_items:

            col1, col2 = st.columns([5, 1])

            # 대화 선택 버튼
            with col1:

                if st.button(
                    chat["title"],
                    key=f"select_{chat_id}",
                    use_container_width=True,
                    type=(
                        "primary"
                        if chat_id == st.session_state.current_chat_id
                        else "secondary"
                    )
                ):

                    st.session_state.current_chat_id = chat_id
                    st.rerun()

            # 대화 삭제 버튼
            with col2:

                if st.button(
                    "✕",
                    key=f"delete_{chat_id}"
                ):

                    delete_chat(chat_id)
                    st.rerun()

    st.divider()

    # 전체 대화 초기화
    if st.button(
        "전체 대화 초기화",
        key="clear_all_chats",
        use_container_width=True
    ):

        st.session_state.chat_history = {}
        st.session_state.current_chat_id = None

        save_chat_history()

        st.rerun()


# ==========================================
# 8. 현재 대화 불러오기
# ==========================================

current_chat_id = st.session_state.current_chat_id

current_chat = None

if (
    current_chat_id is not None
    and current_chat_id in st.session_state.chat_history
):

    current_chat = st.session_state.chat_history[current_chat_id]


# ==========================================
# 9. 메인 화면
# ==========================================

st.title("Personal RAG Chatbot")

st.caption("나의 개인 정보를 바탕으로 답변하는 AI 챗봇입니다.")

st.divider()


# ==========================================
# 10. 이전 대화 출력
# ==========================================

if current_chat is not None:

    for message in current_chat["messages"]:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

else:

    # 새 대화 화면
    st.info("새로운 대화를 시작해 보세요!")


# ==========================================
# 11. 질문 입력
# ==========================================

question = st.chat_input("무엇이든 질문해 보세요.")


if question:

    # 현재 대화가 없으면 첫 질문 입력 시 생성
    if (
        st.session_state.current_chat_id is None
        or st.session_state.current_chat_id
        not in st.session_state.chat_history
    ):

        chat_id = str(uuid.uuid4())

        current_chat = {
            "title": question[:25],
            "messages": []
        }

        st.session_state.chat_history[chat_id] = current_chat

        st.session_state.current_chat_id = chat_id

        current_chat_id = chat_id

    else:

        current_chat_id = st.session_state.current_chat_id

        current_chat = st.session_state.chat_history[current_chat_id]

    # 첫 질문을 대화 제목으로 설정
    if len(current_chat["messages"]) == 0:

        current_chat["title"] = question[:25]

    # 사용자 질문 저장
    current_chat["messages"].append({
        "role": "user",
        "content": question
    })

    save_chat_history()

    # 사용자 질문 출력
    with st.chat_message("user"):

        st.markdown(question)

    # ======================================
    # 12. RAG 답변 생성
    # ======================================

    with st.chat_message("assistant"):

        with st.spinner("답변을 생성하고 있습니다..."):

            try:

                answer = ask_question(
                    collection,
                    client,
                    question
                )

                st.markdown(answer)

            except Exception as e:

                answer = f"오류가 발생했습니다: {e}"

                st.error(answer)

    
    # AI 답변 저장
    current_chat["messages"].append({
        "role": "assistant",
        "content": answer
    })

    # 최종 대화 기록 저장
    save_chat_history()

    # 사이드바를 즉시 갱신
    st.rerun()
