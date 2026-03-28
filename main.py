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


class CareerAnalyticsEngine:
    def __init__(self, source_path):
        self.source_path = source_path
        file_id = os.path.basename(source_path).split('.')[0]
        self.db_path = f"./vector_store_{file_id}"

        # [ENGINE CONFIGURATION]
        # API 할당량 초과 시 아래 목록 중 다른 모델로 교체하여 실행하십시오.

        # Candidate 1: gemini-2.0-flash (Default - High Performance)
        self.selected_model = "models/gemini-2.0-flash"

        # Candidate 2: gemini-2.0-flash-lite (Recommended for Quota issues)
        # self.selected_model = "models/gemini-2.0-flash-lite"

        # Candidate 3: gemini-3.1-flash-lite-preview (Next-Gen Preview)
        # self.selected_model = "models/gemini-3.1-flash-lite-preview"

        # Candidate 4: gemini-flash-latest (Stable Alias)
        # self.selected_model = "models/gemini-flash-latest"

        self.embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        self.llm = ChatGoogleGenerativeAI(
            model=self.selected_model,
            temperature=0.0,
            top_p=1.0
        )

    def synchronize_data(self):
        """데이터 소스 동기화 및 벡터 인덱스 로드"""
        if os.path.exists(self.db_path):
            print(f"[SYSTEM] [{datetime.now().strftime('%H:%M:%S')}] 기존 인덱스 로드 성공: {self.db_path}")
            vector_store = Chroma(persist_directory=self.db_path, embedding_function=self.embeddings)
        else:
            print(f"[SYSTEM] [{datetime.now().strftime('%H:%M:%S')}] 신규 데이터 분석 및 인덱싱 개시...")
            loader = PyPDFLoader(self.source_path)
            docs = loader.load()

            text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=120)
            splits = text_splitter.split_documents(docs)

            vector_store = Chroma(persist_directory=self.db_path, embedding_function=self.embeddings)

            batch_size = 30
            for i in range(0, len(splits), batch_size):
                batch = splits[i: i + batch_size]
                vector_store.add_documents(batch)
                if i + batch_size < len(splits):
                    print(f"[PROCESS] 데이터 벡터화 진행 중... ({int((i + batch_size) / len(splits) * 100)}%)")
                    time.sleep(60)
            print("[SYSTEM] 데이터 동기화 프로세스 정상 종료.")

        return vector_store.as_retriever(search_kwargs={"k": 3})

    def configure_retrieval_chain(self, retriever):
        """전문가용 정보 추출 및 분석 로직 구성"""
        system_prompt = (
            "당신은 엔지니어 '정서영'에 대한 정량적 역량 데이터를 제공하는 '커리어 분석 시스템'입니다. "
            "반드시 제공된 컨텍스트(Context)에 근거하여 기술적 사실만을 대답하십시오."
            "\n\n"
            "**운영 프로토콜:**"
            "1. 문체: 감정을 배제하고 전문적인 경어체를 사용하십시오."
            "2. 구조: [Core Summary] - [Technical Evidence] - [Project Impact] 순으로 구성하십시오."
            "3. 검증: 문서에 없는 데이터는 'Data Not Found'로 명시하십시오."
            "\n\n"
            "**Analysis Context:**"
            "{context}"
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])
        qa_chain = create_stuff_documents_chain(self.llm, prompt)
        return create_retrieval_chain(retriever, qa_chain)


def main():
    SOURCE_FILE = "data/jsy_resume_public.pdf"

    os.system('cls' if os.name == 'nt' else 'clear')
    print("=" * 75)
    print(f"  ENGINE: SEO-YOUNG CAREER RAG-ANALYTICS [VERSION 1.2]")
    print(f"  STATUS: PRODUCTION READY | TIMESTAMP: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 75)

    if not os.path.exists(SOURCE_FILE):
        print(f"[ERROR] '{SOURCE_FILE}' 파일을 찾을 수 없습니다.")
        return

    engine = CareerAnalyticsEngine(SOURCE_FILE)
    retriever = engine.synchronize_data()
    chain = engine.configure_retrieval_chain(retriever)

    print(f"\n[INFO] 현재 활성화된 모델: {engine.selected_model}")
    print("[READY] 시스템에 질문을 입력하십시오. (EXIT: 세션 종료)")
    print("-" * 75)
    print("  [권장 분석 쿼리]")
    print("  > 1. 후보자의 AI 모델 활용 능력 및 데이터 분석 역량 요약")
    print("  > 2. MOT 프로젝트의 '216회 실험'을 통한 기술적 성과 분석")
    print("  > 3. 수질 데이터 분석에서 XGBoost를 활용한 정책 사각지대 규명 과정")
    print("-" * 75)

    while True:
        query = input("\n[QUERY] > ")
        if query.upper() in ['EXIT', 'QUIT', 'Q', '종료']:
            print("[TERMINATED] 분석 세션을 종료합니다.")
            break

        print("[COMPUTING...]", end="\r")
        try:
            response = chain.invoke({"input": query})
            print(" " * 20, end="\r")
            print(f"\n[ANALYSIS REPORT]\n{response['answer']}")
            print("\n" + "=" * 75)
        except Exception:
            # 할당량 초과 시 대응 안내 멘트 강화
            print("\n" + "!" * 75)
            print("[RESOURCE_EXHAUSTED] Google API 무료 티어 할당량이 초과되었습니다.")
            print("1. 약 60초 후 다시 시도해 주십시오.")
            print(f"2. 지속될 경우 코드 상단의 'selected_model'을 다른 모델로 변경하십시오.")
            print(f"   (현재 모델: {engine.selected_model})")
            print("!" * 75)


if __name__ == "__main__":
    main()