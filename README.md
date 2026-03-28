# 💼 Career RAG-Analytics Engine v2.0 (Web Edition)

> **"정서영의 커리어 엔진입니다."**

본 프로젝트는 **Retrieval-Augmented Generation (RAG)** 기술을 활용하여 후보자 '정서영'의 기술적 역량과 프로젝트 데이터를 정밀 분석하고 시각화하는 지능형 에이전트 시스템입니다. v2.0에서는 Streamlit 기반의 대화형 UI와 멀티 모델 페일오버(Failover) 기능을 도입하여 서비스 완성도를 높였습니다.

---

## 🚀 Key Features

### 1. Interactive Intelligence (v2.0 Update)
- **Streamlit Web UI:** 터미널 환경을 벗어나 사용자 친화적인 채팅 인터페이스 제공
- **One-Click Analysis:** 'MOT 프로젝트 분석', '기술 역량 요약' 등 핵심 쿼리를 버튼 하나로 즉시 실행
- **Session State Management:** 대화 맥락을 유지하여 연속적인 정보 탐색 가능

### 2. High-Precision RAG Engine
- **Objective Analysis:** `temperature=0.0` 설정을 통해 환각(Hallucination)을 최소화하고 팩트 위주의 데이터 추출
- **Advanced Retrieval:** `RecursiveCharacterTextSplitter`를 통한 정밀한 청킹 및 `Chroma DB` 기반의 고성능 벡터 검색
- **Professional Persona:** 채용 담당자의 관점에서 정량적 수치(예: 0.03L 임계값, 216회 실험) 위주의 보고서 생성

### 3. Engineering Reliability
- **Multi-Model Support:** API 할당량 초과 시를 대비한 6종의 Gemini 모델 후보군(Flash, Lite, Pro 등) 구성
- **Failover Logic:** [RESOURCE_EXHAUSTED] 에러 발생 시 시각화된 시스템 장애 보고 및 대응 가이드 출력

---

## 🛠 Tech Stack

| Category      | Technology                        |
|:--------------|:----------------------------------|
| **Language**  | Python 3.10+                      |
| **Framework** | LangChain, Streamlit              |
| **LLM**       | Google Gemini 2.0 Flash (Default) |
| **Vector DB** | Chroma DB                         |
| **Embedding** | Google Generative AI Embeddings   |

---

## 📦 Project Structure

```text
RAG-Career-Engine/
├── data/
│   └── jsy_resume_public.pdf      # 분석 대상 커리어 데이터 (PDF)
├── app.py                         # v2.0 Streamlit 웹 어플리케이션 로직
├── main.py                        # v1.2 터미널 기반 분석 로직 (Legacy)
├── .env.example                   # API Key 설정 가이드
├── .gitignore                     # 보안 및 환경설정 제외 목록
├── requirements.txt               # 의존성 라이브러리 목록
└── README.md                      # 프로젝트 명세서
```

