# 💼 Career RAG-Analytics Engine v1.2

본 프로젝트는 **Retrieval-Augmented Generation (RAG)** 기술을 활용하여 후보자 '정서영'의 기술적 역량 및 프로젝트 데이터를 정밀 분석하는 전문 에이전트 시스템입니다.

## 🛠 Tech Stack
- **Framework:** LangChain, LangChain-Chroma
- **LLM:** Google Gemini 2.0 Flash (Optimized for factual consistency)
- **Embedding:** Google Generative AI Embeddings
- **Vector Store:** Chroma DB

## 🚀 Key Features
- **Objective Analysis:** `temperature=0.0` 설정을 통한 데이터 기반의 객관적 정보 추출
- **Advanced Retrieval:** 이력서 특화 Chunking 전략 (RecursiveCharacterTextSplitter)
- **Error Handling:** Quota 초과 시 모델 자동 전환 가이드 및 예외 처리 로직 구현
