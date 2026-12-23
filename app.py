import os
import requests
import streamlit as st

BASE_URL = "https://api.football-data.org/v4"

LEAGUES = {
    "프리미어리그 (PL)": "PL",
    "라리가 (PD)": "PD",
    "분데스리가 (BL1)": "BL1",
    "세리에 A (SA)": "SA",
    "리그 1 (FL1)": "FL1",
}

FALLBACK_MATCHES = [
    {"home": "Arsenal", "away": "Chelsea", "status": "SCHEDULED", "utcDate": "SAMPLE"},
    {"home": "Liverpool", "away": "Man City", "status": "SCHEDULED", "utcDate": "SAMPLE"},
]


def get_api_token() -> str:
    raw = ""
    try:
        if "FOOTBALL_DATA_API_KEY" in st.secrets:
            raw = str(st.secrets["FOOTBALL_DATA_API_KEY"])
    except Exception:
        raw = ""

    if not raw:
        raw = os.getenv("FOOTBALL_DATA_API_KEY", "")

    cleaned = raw.strip().strip('"').strip("'").strip()
    cleaned = cleaned.encode("ascii", "ignore").decode("ascii").strip()
    return cleaned


@st.cache_data(ttl=300)
def fetch_league_matches(league_code: str, token: str):
    clean_token = (token or "").encode("ascii", "ignore").decode("ascii").strip()
    if not clean_token:
        return (
            FALLBACK_MATCHES,
            "API 키가 없어 기본 샘플 경기 데이터로 표시 중입니다.",
        )

    headers = {"X-Auth-Token": clean_token}
    url = f"{BASE_URL}/competitions/{league_code}/matches"

    try:
        resp = requests.get(url, headers=headers, timeout=15)
    except Exception as exc:
        return FALLBACK_MATCHES, f"API 요청 중 오류가 발생해 샘플 데이터를 표시합니다: {exc}"

    if resp.status_code != 200:
        return (
            FALLBACK_MATCHES,
            f"API 호출 실패 (상태 코드 {resp.status_code}). 샘플 데이터를 표시합니다.",
        )

    payload = resp.json()
    matches = []
    for item in payload.get("matches", [])[:20]:
        matches.append(
            {
                "home": item.get("homeTeam", {}).get("name", "Home"),
                "away": item.get("awayTeam", {}).get("name", "Away"),
                "status": item.get("status", "UNKNOWN"),
                "utcDate": item.get("utcDate", ""),
            }
        )
    return matches, None


st.set_page_config(page_title="AI 축구 승률 예측기", page_icon="⚽", layout="centered")
st.title("⚽ AI 축구 승률 예측기 (경기·휴식일·Elo 자동 연동)")

API_TOKEN = get_api_token()

selected_league_label = st.selectbox("리그 선택", list(LEAGUES.keys()))
league_code = LEAGUES[selected_league_label]

data, notice = fetch_league_matches(league_code, API_TOKEN)
if notice:
    st.info(notice)

st.subheader("불러온 경기 목록")
st.dataframe(data, use_container_width=True)

if st.button("승률 예측 실행"):
    st.success(f"{selected_league_label} 기준 {len(data)}경기 모의 예측을 완료했습니다.")
