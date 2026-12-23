from datetime import datetime
import json
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd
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


def load_squad_ratings() -> dict:
    """저장소 루트의 squad_ratings.json에서 팀별 선수 기량/결장 보정(-10~+10)을 읽음"""
    path = Path(__file__).resolve().parent / "squad_ratings.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _parse_dt(iso_str: str) -> datetime | None:
    if not iso_str:
        return None
    try:
        return datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
    except ValueError:
        return None


@st.cache_data(ttl=300)
def fetch_all_matches(league_code: str, token: str):
    clean_token = (token or "").encode("ascii", "ignore").decode("ascii").strip()
    if not clean_token:
        return [], "API 키가 없어 실시간 전적/일정을 불러올 수 없습니다. Secrets에 FOOTBALL_DATA_API_KEY를 넣어 주세요."

    headers = {"X-Auth-Token": clean_token}
    url = f"{BASE_URL}/competitions/{league_code}/matches"
    try:
        resp = requests.get(url, headers=headers, timeout=15)
    except Exception as exc:
        return [], f"API 요청 오류: {exc}"

    if resp.status_code != 200:
        return [], f"API 호출 실패 (상태 코드 {resp.status_code})"

    return resp.json().get("matches", []), None


def build_team_states(matches: list[dict]):
    elo = {}
    gf = {}
    ga = {}
    gp = {}
    last_dt = {}

    finished = [
        m for m in matches
        if m.get("status") == "FINISHED"
        and m.get("score", {}).get("fullTime", {}).get("home") is not None
        and m.get("score", {}).get("fullTime", {}).get("away") is not None
    ]
    finished.sort(key=lambda m: m.get("utcDate", ""))

    for m in finished:
        h = m["homeTeam"]["name"]
        a = m["awayTeam"]["name"]
        hs = int(m["score"]["fullTime"]["home"])
        as_ = int(m["score"]["fullTime"]["away"])
        dt = _parse_dt(m.get("utcDate", ""))

        for t in (h, a):
            elo.setdefault(t, 1500.0)
            gf.setdefault(t, 0.0)
            ga.setdefault(t, 0.0)
            gp.setdefault(t, 0)

        exp_h = 1.0 / (1.0 + 10.0 ** (-((elo[h] + 60.0) - elo[a]) / 400.0))
        actual_h = 1.0 if hs > as_ else (0.5 if hs == as_ else 0.0)
        k = 24.0 * (1.0 + 0.5 * math.log1p(abs(hs - as_)))
        delta = k * (actual_h - exp_h)

        elo[h] += delta
        elo[a] -= delta

        gf[h] += hs
        ga[h] += as_
        gp[h] += 1

        gf[a] += as_
        ga[a] += hs
        gp[a] += 1

        if dt:
            last_dt[h] = dt
            last_dt[a] = dt

    states = {}
    for team in set(elo) | set(gp):
        n = max(gp.get(team, 0), 1)
        states[team] = {
            "elo": elo.get(team, 1500.0),
            "att": gf.get(team, 1.3 * n) / n,
            "def": ga.get(team, 1.3 * n) / n,
            "gp": gp.get(team, 0),
            "last_dt": last_dt.get(team),
        }
    return states, len(finished)


def rest_adjustment(team_state: dict | None, match_dt: datetime | None) -> tuple[float, float | None, float]:
    if not team_state or not team_state.get("last_dt") or not match_dt:
        return 0.0, None, 1.0
    days = (match_dt - team_state["last_dt"]).total_seconds() / 86400.0
    if days < 0:
        return 0.0, None, 1.0
    if days < 3.0:
        return -35.0 * (3.0 - days), round(days, 1), 0.90
    if days <= 8.0:
        return 10.0, round(days, 1), 1.03
    return -12.0, round(days, 1), 0.97


def sample_goals(rng: np.random.Generator, lam: float, n_sims: int, dispersion: float = 1.18) -> np.ndarray:
    """포아송보다 현실적인 득점 변동성(과분산)을 반영한 시뮬레이션"""
    # 감마-포아송 혼합으로 핵심 선수 폼/경기 흐름 변동을 반영
    shape = max(0.5, lam / max(dispersion - 1.0, 0.05))
    scale = lam / shape
    lam_sim = rng.gamma(shape=shape, scale=scale, size=n_sims)
    return rng.poisson(np.clip(lam_sim, 0.05, 6.0))


def simulate_matches(
    upcoming: list[dict],
    states: dict,
    squad_adj: dict,
    n_sims: int = 20000,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    league_avg_goals = float(np.mean([s["att"] for s in states.values()])) if states else 1.35
    league_avg_goals = max(0.8, min(2.2, league_avg_goals))

    rows = []
    for m in upcoming:
        h = m["homeTeam"]["name"]
        a = m["awayTeam"]["name"]
        dt = _parse_dt(m.get("utcDate", ""))

        hs_state = states.get(h, {"elo": 1500.0, "att": league_avg_goals, "def": league_avg_goals, "gp": 0})
        as_state = states.get(a, {"elo": 1500.0, "att": league_avg_goals, "def": league_avg_goals, "gp": 0})

        h_rest_elo, h_days, h_rest_mult = rest_adjustment(hs_state, dt)
        a_rest_elo, a_days, a_rest_mult = rest_adjustment(as_state, dt)

        h_sq = float(squad_adj.get(h, 0.0))  # -10 ~ +10
        a_sq = float(squad_adj.get(a, 0.0))

        # 선수 기량 보정: 1점당 약 Elo 12점 및 득/실점 효율 ~1.8% 반영
        h_eff_elo = hs_state["elo"] + 60.0 + h_rest_elo + h_sq * 12.0
        a_eff_elo = as_state["elo"] + a_rest_elo + a_sq * 12.0
        elo_factor = math.exp((h_eff_elo - a_eff_elo) / 550.0)

        h_att_mult = 1.0 + h_sq * 0.018
        a_att_mult = 1.0 + a_sq * 0.018
        h_def_mult = max(0.75, 1.0 - h_sq * 0.010)
        a_def_mult = max(0.75, 1.0 - a_sq * 0.010)

        lam_h = max(
            0.25,
            min(
                4.5,
                league_avg_goals
                * (hs_state["att"] / league_avg_goals)
                * (as_state["def"] / league_avg_goals)
                * (elo_factor ** 0.45)
                * h_rest_mult
                * h_att_mult
                * a_def_mult,
            ),
        )
        lam_a = max(
            0.25,
            min(
                4.5,
                league_avg_goals
                * (as_state["att"] / league_avg_goals)
                * (hs_state["def"] / league_avg_goals)
                / (elo_factor ** 0.45)
                * a_rest_mult
                * a_att_mult
                * h_def_mult,
            ),
        )

        sim_h = sample_goals(rng, lam_h, n_sims)
        sim_a = sample_goals(rng, lam_a, n_sims)

        home_win = float(np.mean(sim_h > sim_a)) * 100.0
        draw = float(np.mean(sim_h == sim_a)) * 100.0
        away_win = float(np.mean(sim_h < sim_a)) * 100.0
        max_prob = max(home_win, draw, away_win)
        confidence = "높음" if max_prob >= 55 else ("보통" if max_prob >= 43 else "접전/이변주의")

        rows.append(
            {
                "경기일시(UTC)": m.get("utcDate", ""),
                "홈": h,
                "원정": a,
                "선수보정(홈/원정)": f"{h_sq:+.1f} / {a_sq:+.1f}",
                "휴식일(홈/원정)": f"{h_days if h_days is not None else '-'} / {a_days if a_days is not None else '-'}",
                "홈승(%)": round(home_win, 1),
                "무(%)": round(draw, 1),
                "원정승(%)": round(away_win, 1),
                "예상 xG": f"{lam_h:.2f} - {lam_a:.2f}",
                "예상 스코어": f"{int(np.rint(np.mean(sim_h)))} - {int(np.rint(np.mean(sim_a)))}",
                "신뢰도": confidence,
            }
        )

    return pd.DataFrame(rows)


st.set_page_config(page_title="AI 축구 승률 예측기", page_icon="⚽", layout="wide")
st.title("⚽ AI 축구 승률 예측기 (Elo·휴식일·선수기량·20,000회 시뮬레이션)")

API_TOKEN = get_api_token()
selected_league_label = st.selectbox("리그 선택", list(LEAGUES.keys()))
league_code = LEAGUES[selected_league_label]

col1, col2 = st.columns(2)
with col1:
    n_sims = st.select_slider("시뮬레이션 횟수", options=[5000, 10000, 20000, 50000], value=20000)
with col2:
    limit_matches = st.slider("예측할 예정 경기 수", min_value=5, max_value=20, value=10)

matches, err = fetch_all_matches(league_code, API_TOKEN)
if err:
    st.warning(err)
    st.stop()

states, finished_count = build_team_states(matches)
upcoming = [m for m in matches if m.get("status") in {"SCHEDULED", "TIMED"}]
upcoming.sort(key=lambda m: m.get("utcDate", ""))
upcoming = upcoming[:limit_matches]

st.caption(f"반영된 종료 경기: {finished_count}경기 · 분석 대상 예정 경기: {len(upcoming)}경기 · 시뮬레이션: {n_sims:,}회")

if not upcoming:
    st.info("현재 API에 예정(SCHEDULED/TIMED) 경기가 없습니다.")
    st.stop()

saved_ratings = load_squad_ratings()
squad_adj = {}
with st.expander("선수 개인 기량 / 주전 결장 보정 (-10 ~ +10)"):
    teams_in_scope = sorted({m["homeTeam"]["name"] for m in upcoming} | {m["awayTeam"]["name"] for m in upcoming})
    cols = st.columns(2)
    for idx, team in enumerate(teams_in_scope):
        default_val = float(saved_ratings.get(team, 0.0))
        default_val = max(-10.0, min(10.0, default_val))
        with cols[idx % 2]:
            squad_adj[team] = st.slider(f"{team}", -10.0, 10.0, default_val, 0.5, key=f"sq_{team}")

pred_df = simulate_matches(upcoming, states, squad_adj, n_sims=n_sims)
st.dataframe(pred_df, use_container_width=True)
