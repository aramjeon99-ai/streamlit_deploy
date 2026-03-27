"""
OpenAI Chat Completions API를 사용하는 Streamlit 챗봇.
Streamlit Community Cloud: Main file path에 이 파일을 지정하고 Secrets에 OPENAI_API_KEY를 설정하세요.
"""

from __future__ import annotations

import os
from typing import Any

import streamlit as st
from openai import OpenAI


def _get_secret(key: str, default: str | None = None) -> str | None:
    """로컬 secrets.toml / Cloud Secrets / 환경 변수 순으로 조회."""
    try:
        v = st.secrets[key]
        if v is not None and str(v).strip():
            return str(v).strip()
    except (FileNotFoundError, KeyError, TypeError):
        pass
    return os.environ.get(key, default)


@st.cache_resource(show_spinner=False)
def _openai_client(api_key: str) -> OpenAI:
    return OpenAI(api_key=api_key)


def _client() -> OpenAI | None:
    api_key = _get_secret("OPENAI_API_KEY")
    if not api_key:
        return None
    return _openai_client(api_key)


def _build_messages(system_prompt: str, history: list[dict[str, Any]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for m in history:
        role = m["role"]
        content = m["content"]
        if role in ("user", "assistant") and content:
            out.append({"role": role, "content": content})
    return out


def run_app() -> None:
    st.set_page_config(
        page_title="OpenAI 챗봇",
        page_icon="💬",
        layout="centered",
        initial_sidebar_state="expanded",
    )

    st.title("OpenAI 챗봇")
    st.caption("Chat Completions API · 스트리밍 응답")

    client = _client()
    if client is None:
        st.error(
            "API 키가 없습니다. 로컬: `.streamlit/secrets.toml`에 `OPENAI_API_KEY`를 넣거나 "
            "환경 변수 `OPENAI_API_KEY`를 설정하세요. "
            "Streamlit Cloud: 앱 설정 → Secrets에 동일 키를 추가하세요."
        )
        st.stop()

    default_model = _get_secret("OPENAI_MODEL", "gpt-4o-mini") or "gpt-4o-mini"

    with st.sidebar:
        st.subheader("모델")
        model = st.text_input("모델 ID", value=default_model, help="예: gpt-4o-mini, gpt-4o")
        st.subheader("시스템 프롬프트")
        system_prompt = st.text_area(
            "역할·톤",
            value="당신은 친절하고 정확한 도우미입니다. 불확실하면 그렇게 말합니다.",
            height=120,
        )
        if st.button("대화 초기화", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        with st.expander("Streamlit Cloud 배포 설정"):
            st.markdown(
                """
1. GitHub에 저장소를 푸시합니다.
2. [share.streamlit.io](https://share.streamlit.io)에서 **New app** → 저장소·브랜치 선택.
3. **Main file path**에 `openai_chatbot.py` 입력.
4. **Advanced settings**에서 Python 버전을 선택하고, **Secrets**에 아래 형식으로 저장:

```toml
OPENAI_API_KEY = "sk-..."
# 선택: OPENAI_MODEL = "gpt-4o-mini"
```

5. **Deploy** 후 앱 URL로 접속합니다.
                """
            )

    if "messages" not in st.session_state:
        st.session_state.messages: list[dict[str, Any]] = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("메시지를 입력하세요"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        messages = _build_messages(system_prompt, st.session_state.messages)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            full = ""
            try:
                stream = client.chat.completions.create(
                    model=model.strip() or default_model,
                    messages=messages,
                    stream=True,
                )
                for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if delta and delta.content:
                        full += delta.content
                        placeholder.markdown(full + "▌")
                placeholder.markdown(full)
            except Exception as e:
                placeholder.error(f"요청 실패: {e}")
                st.session_state.messages.pop()
                st.stop()

        st.session_state.messages.append({"role": "assistant", "content": full})


# Community Cloud는 이 스크립트를 엔트리로 실행합니다. 최상위에서 run_app()을 호출합니다.
run_app()
