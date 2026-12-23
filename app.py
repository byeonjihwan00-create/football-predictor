import hashlib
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
    {"home": "Arsenal FC", "away": "Chelsea FC", "status": "TIMED", "utcDate": "2026-12-26T15:00:00Z"},
    {"home": "Liverpool FC", "away": "Manchester City FC", "status": "TIMED", "utcDate": "2026-12-27T16:30:00Z"},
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
    return cleaned.encode("ascii", "ignore").decode("ascii").strip()


def _team_rating(name: str) -> float:
    digest = hashlib.md5(name.encode("utf-8")).hexdigest()
    return 1450.0 + (int(digest[:4], 16) % 260)


def predict_matches(matches: list[dict]) -> list[dict]:
    rows = []
    for m in matches:
        home = m["home"]
        away = m["away"]
        home_elo = _team_rating(home) + 65.0
        away_elo = _team_rating(away)

        diff = (home_elo - away_elo) / 400.0
        home_win = 1.0 / (1.0 + 10.0 ** (-diff))
        draw = max(0.14, 0.28 - abs(home_win - 0.5) * 0.35)
        total = home_win + draw + (1.0 - home_win)
        home_pct = round((home_win / total) * 100, 1)
        draw_pct = round((draw / total) * 100, 1)
        away_pct = round(max(0.0, 100.0 - home_pct - draw_pct), 1)

        home_xg = round(1.1 + (home_pct / 100.0) * 1.6, 1)
        away_xg = round(0.8 + (away_pct / 100.0) * 1.5, 1)

        rows.append(
            {
                "경기일시(UTC)": m["utcDate"],
                "상태": m["status"],
                "홈": home,
                "원정": away,
                "홈승(%)": home_pct,
                "무(%)": draw_pct,
                "원정승(%)": away_pct,
                "예상 스코어": f"{round(home_xg)} - {round(away_xg)}",
            }
        )
    return rows


@st.cache_data(ttl=300)
def fetch_league_matches(league_code: str, token: str):
    clean_token = (token or "").encode("ascii", "ignore").decode("ascii").strip()
    if not clean_token:
        return FALLBACK_MATCHES, "API 키가 없어 샘플 예정 경기로 표시 중입니다."

    headers = {"X-Auth-Token": clean_token}
    url = f"{BASE_URL}/competitions/{league_code}/matches"

    try:
        resp = requests.get(url, headers=headers, timeout=15)
    except Exception as exc:
        return FALLBACK_MATCHES, f"API 요청 오류로 샘플 경기를 표시합니다: {exc}"

    if resp.status_code != 200:
        return FALLBACK_MATCHES, f"API 응답 {resp.status_code}로 샘플 경기를 표시합니다."

    raw_matches = resp.json().get("matches", [])
    upcoming = [
        {
            "home": item.get("homeTeam", {}).get("name", "Home"),
            "away": item.get("awayTeam", {}).get("name", "Away"),
            "status": item.get("status", "UNKNOWN"),
            "utcDate": item.get("utcDate", ""),
        }
        for item in raw_matches
        if item.get("status") in {"SCHEDULED", "TIMED", "IN_PLAY"}
    ]
    upcoming.sort(key=lambda x: x["utcDate"])

    if upcoming:
        return upcoming[:20], f"예정/진행 중 경기 {len(upcoming[:20])}건을 불러왔습니다."

    recent_finished = [
        {
            "home": item.get("homeTeam", {}).get("name", "Home"),
            "away": item.get("awayTeam", {}).get("name", "Away"),
            "status": item.get("status", "FINISHED"),
            "utcDate": item.get("utcDate", ""),
        }
        for item in raw_matches[-20:]
    ]
    return recent_finished, "예정 경기가 없어 최근 경기 20건을 참고용으로 표시합니다."


st.set_page_config(page_title="AI 축구 승률 예측기", page_icon="⚽", layout="centered")
st.title("⚽ AI 축구 승률 예측기 (예정 경기·승률 계산)")

API_TOKEN = get_api_token()
selected_league_label = st.selectbox("리그 선택", list(LEAGUES.keys()))
league_code = LEAGUES[selected_league_label]

matches, notice = fetch_league_matches(league_code, API_TOKEN)
if notice:
    st.info(notice)

st.subheader("불러온 경기 목록")
st.dataframe(matches, use_container_width=True)

if st.button("승률 예측 실행"):
    pred_df = predict_matches(matches)
    st.success(f"{selected_league_label} 기준 {len(pred_df)}경기 예측을 완료했습니다.")
    st.dataframe(pred_df, use_container_width=True)
