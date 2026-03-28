import streamlit as st
import os
import time
from datetime import datetime
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain

load_dotenv()

# --- 페이지 설정 ---
st.set_page_config(
    page_title="SEO-YOUNG : AI Career Analytics",
    page_icon="💼",
    layout="wide"
)

# --- 스타일링 (터미널 경고창 및 버튼 디자인) ---
st.markdown("""
    <style>
    .quota-error { 
        background-color: white; 
        border: 2px solid black; 
        padding: 20px; 
        font-family: 'Courier New', Courier, monospace;
        color: black;
        line-height: 1.5;
    }
    .stButton > button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #f0f2f6;
        border: 1px solid #d1d1d1;
    }
    .stChatMessage { border-radius: 5px; }
    </style>
    """, unsafe_allow_html=True)


class CareerAnalyticsEngine:
    def __init__(self, source_path):
        self.source_path = source_path
        file_id = os.path.basename(source_path).split('.')[0]
        self.db_path = f"./vector_store_{file_id}"

        # [ENGINE CONFIGURATION]
        # API Quota 및 성능 요구사항에 따라 모델 세그먼트를 변경하여 운용하십시오.

        # 1. Standard: gemini-2.0-flash (Default - Balanced Performance)
        # self.selected_model = "models/gemini-2.0-flash"

        # 2. Optimized: gemini-2.0-flash-lite (High Speed / Quota Efficiency)
        # self.selected_model = "models/gemini-2.0-flash-lite"

        # 3. Premium: gemini-2.0-pro-exp-02-05 (Advanced Reasoning - Preview)
        # self.selected_model = "models/gemini-2.0-pro-exp-02-05"

        # 4. Next-Gen: gemini-3.1-flash-lite-preview (Future Roadmap Preview)
        self.selected_model = "models/gemini-3.1-flash-lite-preview"

        # 5. Legacy High: gemini-1.5-pro (Established Reasoning Reliability)
        # self.selected_model = "models/gemini-1.5-pro"

        # 6. Legacy Lite: gemini-1.5-flash-8b (High Throughput / Minimum Latency)
        # self.selected_model = "models/gemini-1.5-flash-8b"

        self.embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        self.llm = ChatGoogleGenerativeAI(
            model=self.selected_model,
            temperature=0.0,
            top_p=1.0
        )

    def get_chain(self):
        if not os.path.exists(self.db_path):
            loader = PyPDFLoader(self.source_path)
            docs = loader.load()
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=120)
            splits = text_splitter.split_documents(docs)
            vector_store = Chroma.from_documents(
                documents=splits,
                embedding=self.embeddings,
                persist_directory=self.db_path
            )
        else:
            vector_store = Chroma(persist_directory=self.db_path, embedding_function=self.embeddings)

        retriever = vector_store.as_retriever(search_kwargs={"k": 3})

        system_prompt = (
            "당신은 엔지니어 '정서영'에 대한 정량적 역량 데이터를 제공하는 '커리어 분석 시스템'입니다. "
            "반드시 제공된 컨텍스트(Context)에 근거하여 기술적 사실만을 대답하십시오."
            "\n\n**운영 프로토콜:**"
            "\n1. 문체: 전문적인 경어체를 사용하십시오."
            "\n2. 구조: [Core Summary] - [Technical Evidence] - [Project Impact] 순으로 구성하십시오."
            "\n3. 검증: 문서에 없는 데이터는 'Data Not Found'로 명시하십시오."
            "\n\n**Analysis Context:**\n{context}"
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])
        qa_chain = create_stuff_documents_chain(self.llm, prompt)
        return create_retrieval_chain(retriever, qa_chain)


# --- 파일 경로 (사용자 환경에 맞춰 확인) ---
SOURCE_FILE = "data/jsy_resume_public.pdf"

# --- UI 레이아웃 ---
st.title("📄 Career Data Analytics")
st.caption(f"ENGINE: SEO-YOUNG CAREER RAG-ANALYTICS [VERSION 2.0] | STATUS: PRODUCTION READY")

# --- 메인 화면 추천 쿼리 버튼 (3열 배치) ---
st.write("### 💡 Recommended Analysis Queries")
col1, col2, col3 = st.columns(3)

if "messages" not in st.session_state: st.session_state.messages = []
if "temp_input" not in st.session_state: st.session_state.temp_input = ""

with col1:
    if st.button("🛠️ 핵심 기술 역량 요약"):
        st.session_state.temp_input = "후보자 정서영의 핵심 기술 스택 및 숙련도 요약"
with col2:
    if st.button("🧪 MOT 프로젝트 분석"):
        st.session_state.temp_input = "MOT 프로젝트의 '216회 실험'을 통한 기술적 성과 분석"
with col3:
    if st.button("🌊 수질 데이터 분석 검증"):
        st.session_state.temp_input = "수질 데이터 분석에서 XGBoost를 활용한 정책 사각지대 규명 과정 검증"

st.divider()

# --- 채팅 인터페이스 ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("서영 님의 역량에 대해 질문하세요...")

# 버튼 클릭 시 입력값 처리
if st.session_state.temp_input:
    prompt = st.session_state.temp_input
    st.session_state.temp_input = ""

if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("[COMPUTING...]"):
            try:
                if not os.path.exists(SOURCE_FILE):
                    st.error(f"[ERROR] '{SOURCE_FILE}' 파일을 찾을 수 없습니다.")
                else:
                    engine = CareerAnalyticsEngine(SOURCE_FILE)
                    chain = engine.get_chain()
                    response = chain.invoke({"input": prompt})

                    full_response = f"**[ANALYSIS REPORT]**\n\n{response['answer']}"
                    st.markdown(full_response)
                    st.session_state.messages.append({"role": "assistant", "content": full_response})
            except Exception:
                error_html = f"""
                <div class="quota-error">
                {"!" * 70}<br>
                [RESOURCE_EXHAUSTED] Google API 무료 티어 할당량이 초과되었습니다.<br><br>
                1. 약 60초 후 다시 시도해 주십시오.<br>
                2. 지속될 경우 코드 상단의 'selected_model'을 다른 모델로 변경하십시오.<br>
                &nbsp;&nbsp;&nbsp;(현재 모델: {CareerAnalyticsEngine(SOURCE_FILE).selected_model})<br>
                {"!" * 70}
                </div>
                """
                st.markdown(error_html, unsafe_allow_html=True)