from datetime import datetime, timedelta, timezone
import os
import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor

st.set_page_config(page_title="AI 축구 승률 예측기 (자동 입력)", page_icon="⚽", layout="wide")

API_TOKEN = os.getenv("FOOTBALL_DATA_API_KEY", "6a4af6dfc8174dee8589f1e3a9e8e9d6")
BASE_URL = "https://api.football-data.org/v4"
KST = timezone(timedelta(hours=9))

LEAGUES = {
    "프리미어리그 (PL)": "PL",
    "챔피언스리그 (CL)": "CL",
    "라리가 (PD)": "PD",
    "분데스리가 (BL1)": "BL1",
    "세리에 A (SA)": "SA",
}

FALLBACK_PROFILES = {
    "Manchester City": {"elo": 1960, "xg": 2.25, "xga": 0.85, "travel_km": 120, "last_match": None},
    "Arsenal": {"elo": 1935, "xg": 2.05, "xga": 0.88, "travel_km": 140, "last_match": None},
    "Liverpool": {"elo": 1945, "xg": 2.18, "xga": 0.95, "travel_km": 130, "last_match": None},
    "Tottenham Hotspur": {"elo": 1835, "xg": 1.78, "xga": 1.32, "travel_km": 145, "last_match": None},
    "Chelsea": {"elo": 1840, "xg": 1.75, "xga": 1.25, "travel_km": 140, "last_match": None},
    "Manchester United": {"elo": 1810, "xg": 1.52, "xga": 1.35, "travel_km": 125, "last_match": None},
}


def update_elo(home_elo: float, away_elo: float, home_goals: int, away_goals: int, k: float = 24.0):
    expected_home = 1.0 / (1.0 + 10.0 ** ((away_elo - (home_elo + 65.0)) / 400.0))
    expected_away = 1.0 - expected_home

    if home_goals > away_goals:
        actual_home, actual_away = 1.0, 0.0
    elif home_goals < away_goals:
        actual_home, actual_away = 0.0, 1.0
    else:
        actual_home, actual_away = 0.5, 0.5

    goal_diff_mult = max(1.0, np.log(abs(home_goals - away_goals) + 1.0) + 0.6)
    new_home = home_elo + k * goal_diff_mult * (actual_home - expected_home)
    new_away = away_elo + k * goal_diff_mult * (actual_away - expected_away)
    return round(new_home, 1), round(new_away, 1)


@st.cache_data(ttl=600)
def fetch_league_matches(league_code: str, token: str):
    """football-data.org에서 리그 경기 데이터를 불러와 KST 날짜·Elo·최근 경기일·예정 경기를 자동 산출합니다."""
    if not token:
        return None, "API 키가 설정되지 않아 기본 샘플 데이터를 사용 중입니다."

    clean_token = token.strip()
    headers = {"X-Auth-Token": clean_token}
    url = f"{BASE_URL}/competitions/{league_code}/matches"
    resp = requests.get(url, headers=headers, timeout=15)
    if resp.status_code != 200:
        return None, f"API 호출 실패 (상태 코드 {resp.status_code}): {resp.text[:150]}"

    matches = resp.json().get("matches", [])
    finished = [m for m in matches if m.get("status") == "FINISHED"]
    scheduled = [m for m in matches if m.get("status") in ("SCHEDULED", "TIMED")]

    finished.sort(key=lambda x: x.get("utcDate", ""))
    scheduled.sort(key=lambda x: x.get("utcDate", ""))

    elo_map = {}
    gf_map = {}
    ga_map = {}
    played_map = {}
    last_date_map = {}

    for m in finished:
        h_name = m["homeTeam"]["name"]
        a_name = m["awayTeam"]["name"]
        ft = m.get("score", {}).get("fullTime", {})
        hg, ag = ft.get("home"), ft.get("away")
        if hg is None or ag is None:
            continue

        elo_map.setdefault(h_name, 1800.0)
        elo_map.setdefault(a_name, 1800.0)
        gf_map[h_name] = gf_map.get(h_name, 0) + hg
        ga_map[h_name] = ga_map.get(h_name, 0) + ag
        gf_map[a_name] = gf_map.get(a_name, 0) + ag
        ga_map[a_name] = ga_map.get(a_name, 0) + hg
        played_map[h_name] = played_map.get(h_name, 0) + 1
        played_map[a_name] = played_map.get(a_name, 0) + 1

        match_dt = datetime.fromisoformat(m["utcDate"].replace("Z", "+00:00")).astimezone(KST).date()
        last_date_map[h_name] = match_dt
        last_date_map[a_name] = match_dt

        nh, na = update_elo(elo_map[h_name], elo_map[a_name], hg, ag)
        elo_map[h_name], elo_map[a_name] = nh, na

    profiles = {}
    for team, elo in elo_map.items():
        gp = max(1, played_map.get(team, 1))
        profiles[team] = {
            "elo": elo,
            "xg": round(np.clip(gf_map.get(team, 0) / gp, 0.7, 3.2), 2),
            "xga": round(np.clip(ga_map.get(team, 0) / gp, 0.5, 2.8), 2),
            "travel_km": 150,
            "last_match": last_date_map.get(team),
        }

    upcoming_list = []
    for m in scheduled[:25]:
        dt_kst = datetime.fromisoformat(m["utcDate"].replace("Z", "+00:00")).astimezone(KST)
        dt = dt_kst.date()
        time_str = dt_kst.strftime("%H:%M")
        h_name = m["homeTeam"]["name"]
        a_name = m["awayTeam"]["name"]
        upcoming_list.append({
            "label": f"[{dt} {time_str} KST] {h_name} vs {a_name}",
            "date": dt,
            "home": h_name,
            "away": a_name,
        })

    return {"profiles": profiles, "upcoming": upcoming_list}, None


@st.cache_resource
def train_xg_models():
    rng = np.random.default_rng(42)
    n_samples = 1500
    elo_diff = rng.normal(0, 120, n_samples)
    home_xg_base = rng.uniform(1.1, 2.4, n_samples)
    away_xga_base = rng.uniform(0.8, 1.8, n_samples)
    rest_diff = rng.integers(-3, 4, n_samples)
    travel_diff = rng.normal(0, 150, n_samples)
    h2h_diff = rng.uniform(-0.5, 0.5, n_samples)

    X = np.column_stack([elo_diff, home_xg_base, away_xga_base, rest_diff, travel_diff, h2h_diff])
    home_lambda = np.clip(
        0.55 * home_xg_base + 0.45 * away_xga_base + 0.0018 * elo_diff + 0.03 * rest_diff - 0.0003 * travel_diff + 0.12,
        0.25,
        4.2,
    )
    away_lambda = np.clip(
        0.55 * rng.uniform(1.0, 2.2, n_samples) + 0.45 * rng.uniform(0.8, 1.7, n_samples) - 0.0018 * elo_diff - 0.03 * rest_diff,
        0.20,
        3.8,
    )

    y_home = np.clip(rng.poisson(home_lambda) + rng.normal(0, 0.15, n_samples), 0.1, None)
    y_away = np.clip(rng.poisson(away_lambda) + rng.normal(0, 0.15, n_samples), 0.1, None)

    model_home = GradientBoostingRegressor(random_state=42, n_estimators=120, max_depth=3).fit(X, y_home)
    model_away = GradientBoostingRegressor(random_state=42, n_estimators=120, max_depth=3).fit(X, y_away)
    return model_home, model_away


def simulate_match(home_exp_goals: float, away_exp_goals: float, n_sims: int = 100000):
    rng = np.random.default_rng(123)
    h_sim = rng.poisson(max(0.15, home_exp_goals), n_sims)
    a_sim = rng.poisson(max(0.15, away_exp_goals), n_sims)
    home_win = np.mean(h_sim > a_sim) * 100
    draw = np.mean(h_sim == a_sim) * 100
    away_win = np.mean(h_sim < a_sim) * 100
    scores = pd.Series([f"{h} - {a}" for h, a in zip(h_sim, a_sim)]).value_counts(normalize=True).head(5) * 100
    return home_win, draw, away_win, scores


st.title("⚽ AI 축구 승률 예측기 (경기·휴식일·Elo 자동 연동)")

selected_league_label = st.selectbox("리그 선택", list(LEAGUES.keys()))
league_code = LEAGUES[selected_league_label]

data, notice = fetch_league_matches(league_code, API_TOKEN)
if notice:
    st.info(notice)

if data and data["upcoming"]:
    fixture_labels = [item["label"] for item in data["upcoming"]]
    chosen_label = st.selectbox("예정 경기 자동 선택", fixture_labels)
    chosen = next(item for item in data["upcoming"] if item["label"] == chosen_label)
    home_team = chosen["home"]
    away_team = chosen["away"]
    match_date = chosen["date"]
    profiles = data["profiles"]
else:
    profiles = FALLBACK_PROFILES
    teams = list(profiles.keys())
    c1, c2 = st.columns(2)
    home_team = c1.selectbox("홈 팀", teams, index=0)
    away_team = c2.selectbox("원정 팀", [t for t in teams if t != home_team], index=0)
    match_date = datetime.now(KST).date()

n_sims = st.select_slider(
    "시뮬레이션 횟수",
    options=[20000, 50000, 100000, 250000],
    value=100000,
)

h_prof = profiles.get(home_team, {"elo": 1800.0, "xg": 1.5, "xga": 1.2, "travel_km": 150, "last_match": None})
a_prof = profiles.get(away_team, {"elo": 1800.0, "xg": 1.5, "xga": 1.2, "travel_km": 150, "last_match": None})

auto_home_rest = (match_date - h_prof["last_match"]).days if h_prof.get("last_match") else 4
auto_away_rest = (match_date - a_prof["last_match"]).days if a_prof.get("last_match") else 4
home_rest = int(np.clip(auto_home_rest, 1, 14))
away_rest = int(np.clip(auto_away_rest, 1, 14))

st.caption(
    f"자동 반영된 지표 — {home_team}: Elo {h_prof['elo']} / 평균득점 {h_prof['xg']} / 휴식일 {home_rest}일 | "
    f"{away_team}: Elo {a_prof['elo']} / 평균득점 {a_prof['xg']} / 휴식일 {away_rest}일"
)

if st.button("경기 예측 실행", type="primary"):
    elo_diff = (h_prof["elo"] + 65) - a_prof["elo"]
    rest_diff = home_rest - away_rest
    travel_diff = a_prof["travel_km"] - h_prof["travel_km"]

    model_home, model_away = train_xg_models()
    f_home = np.array([[elo_diff, h_prof["xg"], a_prof["xga"], rest_diff, travel_diff, 0.0]])
    f_away = np.array([[-elo_diff, a_prof["xg"], h_prof["xga"], -rest_diff, -travel_diff, 0.0]])

    pred_home_xg = float(np.clip(model_home.predict(f_home)[0], 0.2, 4.5))
    pred_away_xg = float(np.clip(model_away.predict(f_away)[0], 0.2, 4.5))

    home_win, draw, away_win, top_scores = simulate_match(pred_home_xg, pred_away_xg, n_sims=n_sims)

    st.subheader(f"📊 {home_team} vs {away_team} ({match_date})")
    m1, m2, m3 = st.columns(3)
    m1.metric("홈 승률", f"{home_win:.1f}%", delta=f"예상 득점 {pred_home_xg:.2f}")
    m2.metric("무승부 확률", f"{draw:.1f}%")
    m3.metric("원정 승률", f"{away_win:.1f}%", delta=f"예상 득점 {pred_away_xg:.2f}")

    st.markdown(f"### 🎯 예상 스코어 TOP 5 ({n_sims:,}회 시뮬레이션)")
    st.dataframe(
        pd.DataFrame({"스코어(홈-원정)": top_scores.index, "확률(%)": np.round(top_scores.values, 1)}),
        hide_index=True,
        use_container_width=True,
    )