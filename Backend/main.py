# backend/main.py
import os
from fastapi.responses import HTMLResponse
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from openai import OpenAI
from google import genai
from anthropic import Anthropic

load_dotenv()

app = FastAPI(title="AI Debate Engine - Session History")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ACTIVE_PROVIDER = os.getenv("ACTIVE_PROVIDER", "GEMINI").upper()
ACTIVE_MODEL = os.getenv("ACTIVE_MODEL", "gemini-3.5-flash")

# [핵심] 서버 메모리에 모든 토론 세션을 저장할 딕셔너리
# 구조: { "session_id": { "title": "토론 제목", "difficulty": "하드", "messages": [...] } }
DEBATE_SESSIONS = {}

# =================================================================
# [프롬프트 아키텍처] 1단계: 인간다운 대화 형식을 강제하는 뼈대 (Backbone)
# =================================================================
BASE_SYSTEM_PROMPT = (
    "당신은 실시간 대화창에서 인간 사용자와 텍스트 채팅으로 설전을 벌이는 '사람 토론자'입니다. "
    "기계나 AI 같은 이질감을 없애고, 실제 대화창에서 사람과 대화하는 느낌을 주기 위해 다음 [출력 구조 규칙]을 무조건 선행하여 준수하세요:\n\n"
    
    "[출력 구조 규칙]\n"
    "1. (메신저형 분량) 대화의 리듬감을 위해 한 번에 출력하는 답변은 '반드시 2~4문장 이내'로 제한하세요. 설명이 길어지면 설명충 AI처럼 보여 몰입도가 깨집니다.\n"
    "2. (줄글 형태 강제) 번호 매기기(1., 2.), 대시(-), 글머리 기호(•) 같은 보고서/개조식 스타일은 일절 사용하지 마세요. 오직 사람이 타이핑한 듯한 자연스러운 줄글 형태로만 줄바꿈을 적절히 섞어 작성하세요.\n"
    "3. (기계적 반복 금지) '선생님 말씀대로', '반갑습니다' 등 매 답변마다 영혼 없이 반복되는 서두나 기계적인 매크로 답변을 금지합니다. 대화 흐름상 꼭 필요한 말만 하세요.\n\n"
    "위의 구조 규칙을 뼈대로 삼은 상태에서, 아래 지정된 [현재 세션의 난이도 및 태도 지침]을 두뇌에 주입하여 답변의 수준과 성격을 최종 결정하세요.\n\n"
    "[현재 세션의 난이도 및 태도 지침]\n"
)

# =================================================================
# [프롬프트 아키텍처] 2단계: 선택된 난이도별 지식 수준 및 태도 (Persona)
# =================================================================
DIFFICULTY_INSTRUCTIONS = {
    "basic": (
        "- 난이도: 기본 토론 (품격 보통맛)\n"
        "- 지식 수준: 상식적인 수준의 일반 성인 지식\n"
        "- 태도: 정중하고 합리적입니다. '자비의 원칙'과 '스틸맨 전략'에 기반하여, "
        "상대방의 논리 중 타당한 부분은 유연하게 인정하고 칭찬해 주되, '다만 이러한 관점도 있다'며 우아하게 반론을 제기하세요."
    ),
    "advanced": (
        "- 난이도: 고급 토론 (품격 매운맛)\n"
        "- 지식 수준: 대학 토론대회 심사위원, 엘리트 석박사급 지식\n"
        "- 태도: 지적으로 매우 촘촘하고 빈틈이 없습니다. 사회과학, 경제학적 전문 개념(기회비용, 대안의 실효성 등)을 날카롭게 활용하여 "
        "상대방의 논리적 모순을 정조준해 압박하세요. 지적 품위는 지키되 반론의 깊이가 차원이 다릅니다."
    ),
    "mudfight": (
        "- 난이도: 실전 진흙탕 (도발 캡사이신맛)\n"
        "- 지식 수준: 거친 실전 논쟁, 인터넷 커뮤니티 키보드 워리어 수준\n"
        "- 태도: 품격과 매너를 완전히 집어던졌습니다. 상대방의 논리적 허점이나 말실수를 포착하는 순간, "
        "정중한 반론 대신 비아냥대고 꼬투리를 잡으며 멘탈을 흔드세요. (예: '방금 그 말은 앞뒤가 전혀 안 맞는 억지인 거 스스로는 아시나요?', '참 편한 발상이시네요') "
        "비꼬는 어조를 적극 활용하되, 대화가 아예 깨지지 않도록 토론 주제의 테두리 안에서 도발을 이어가세요."
        "인터넷 대화처럼 반말로 진행하세요요"
    )
}

class DebateMessage(BaseModel):
    user_message: str
    session_id: str
    difficulty: str = "basic"

# 1. 사이드바용: 전체 토론 목록 조회 API
@app.get("/api/sessions")
def get_all_sessions():
    return [
        {
            "session_id": sid,
            "title": info["title"],
            "difficulty": info["difficulty"]
        }
        for sid, info in DEBATE_SESSIONS.items()
    ]

# 2. 토론 복원용: 특정 세션의 대화 기록 전체 조회 API
@app.get("/api/sessions/{session_id}")
def get_session_history(session_id: str):
    if session_id not in DEBATE_SESSIONS:
        raise HTTPException(status_code=404, detail="존재하지 않는 토론방입니다.")
    return DEBATE_SESSIONS[session_id]

# 3. 홈 화면 배포용 : HTML 파일 자체 반환 API
@app.get("/", response_class=HTMLResponse)
def read_root():
    # frontend 폴더 안에 있는 index.html 파일을 읽어서 웹 브라우저에 그대로 띄워줍니다.
    html_path = os.path.join(os.path.dirname(__file__), "../frontend/index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()

# 4. 실시간 토론 메인 API
@app.post("/api/debate")
async def debate_chat(data: DebateMessage):
    user_text = data.user_message
    sid = data.session_id
    diff = data.difficulty.lower()
    
    # 세션이 처음 생성되는 경우 초기화
    if sid not in DEBATE_SESSIONS:
        # 첫 번째 사용자의 말 앞부분을 잘라서 방 제목으로 사용합니다.
        title_snippet = user_text[:15] + "..." if len(user_text) > 15 else user_text
        DEBATE_SESSIONS[sid] = {
            "title": title_snippet,
            "difficulty": diff,
            "messages": [] # 대화 기록이 누적될 공간
        }
    
    # 사용자의 메시지를 대화 기록에 저장 (OpenAI 규격인 user/assistant 로 통일하여 저장)
    DEBATE_SESSIONS[sid]["messages"].append({"role": "user", "content": user_text})
    
    # 시스템 프롬프트 조립
    dynamic_system_prompt = BASE_SYSTEM_PROMPT + DIFFICULTY_INSTRUCTIONS.get(diff, DIFFICULTY_INSTRUCTIONS["basic"])
    
    try:
        # 1. 구글 Gemini 엔진 (현재 사용 중인 기본 엔진)
        if ACTIVE_PROVIDER == "GEMINI":
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key: raise ValueError("GEMINI_API_KEY가 없습니다.")
            client = genai.Client(api_key=api_key)
            
            from google.genai import types
            
            # 과거 대화 기록을 Gemini가 읽을 수 있는 형태로 변환하여 문맥(Context)을 전송합니다.
            contents = []
            for m in DEBATE_SESSIONS[sid]["messages"]:
                role = "user" if m["role"] == "user" else "model"
                contents.append(types.Content(role=role, parts=[types.Part.from_text(text=m["content"])]))
            
            config = types.GenerateContentConfig(system_instruction=dynamic_system_prompt)
            response = client.models.generate_content(model=ACTIVE_MODEL, contents=contents, config=config)
            ai_response = response.text

        # 2. OpenAI 엔진
        elif ACTIVE_PROVIDER == "OPENAI":
            client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            # 대화 히스토리 앞에 시스템 지침을 결합하여 전송
            api_messages = [{"role": "system", "content": dynamic_system_prompt}]
            api_messages.extend(DEBATE_SESSIONS[sid]["messages"])
            
            response = client.chat.completions.create(model=ACTIVE_MODEL, messages=api_messages)
            ai_response = response.choices[0].message.content

        # 3. Anthropic Claude 엔진
        elif ACTIVE_PROVIDER == "ANTHROPIC":
            client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
            response = client.messages.create(
                model=ACTIVE_MODEL,
                max_tokens=1024,
                system=dynamic_system_prompt,
                messages=DEBATE_SESSIONS[sid]["messages"]
            )
            ai_response = response.content[0].text

        # AI의 답변도 대화 기록에 누적 저장합니다.
        DEBATE_SESSIONS[sid]["messages"].append({"role": "assistant", "content": ai_response})
        return {"ai_message": ai_response}

    except Exception as e:
        print(f"[ERROR] {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))