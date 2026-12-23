from datetime import datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import streamlit as st

BASE_URL = "https://api.football-data.org/v4"
SIM_COUNT = 20000
RANDOM_SEED = 42
KST = timezone(timedelta(hours=9))

LEAGUES = {
    "프리미어리그 (PL)": "PL",
    "라리가 (PD)": "PD",
    "분데스리가 (BL1)": "BL1",
    "세리에 A (SA)": "SA",
    "리그 1 (FL1)": "FL1",
}

DEFAULT_SQUAD_ELO = {
    "Manchester City FC": 35.0,
    "Arsenal FC": 30.0,
    "Liverpool FC": 32.0,
    "Real Madrid CF": 38.0,
    "FC Barcelona": 32.0,
    "FC Bayern München": 35.0,
    "Inter Milan": 25.0,
    "Paris Saint-Germain FC": 28.0,
}

POS_WEIGHT = {"FW": 1.35, "MF": 1.15, "DF": 1.20, "GK": 1.25}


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


def _parse_dt(iso_str: str) -> datetime | None:
    if not iso_str:
        return None
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _format_kst(iso_str: str) -> str:
    dt = _parse_dt(iso_str)
    if not dt:
        return iso_str
    return dt.astimezone(KST).strftime("%Y-%m-%d %H:%M KST")


def load_lineups_cache() -> dict:
    path = Path(__file__).resolve().parent / "lineups_cache.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def lineup_strength_delta(lineup: list[dict] | None) -> tuple[float, float, int]:
    if not lineup:
        return 1.0, 1.0, 0

    injured_count = sum(1 for p in lineup if p.get("injured"))
    starters = [p for p in lineup if p.get("starter") and not p.get("injured")]
    if len(starters) < 7:
        return 0.96, 1.04, injured_count

    att_scores, def_scores = [], []
    for p in starters:
        pos = str(p.get("pos", "MF")).upper()
        w = POS_WEIGHT.get(pos, 1.0)
        try:
            rating = float(p.get("rating", 7.0))
        except (TypeError, ValueError):
            rating = 7.0
        rel = (rating - 7.0) * 0.04 * w
        if pos in {"FW", "MF"}:
            att_scores.append(rel)
        if pos in {"DF", "GK", "MF"}:
            def_scores.append(rel)

    att_mult = float(np.clip(1.0 + (float(np.mean(att_scores)) if att_scores else 0.0), 0.85, 1.18))
    opp_concede_mult = float(
        np.clip(1.0 - (float(np.mean(def_scores)) if def_scores else 0.0) * 0.6, 0.82, 1.18)
    )
    return att_mult, opp_concede_mult, injured_count


@st.cache_data(ttl=300, show_spinner=False)
def fetch_all_matches(league_code: str, token: str):
    clean_token = (token or "").encode("ascii", "ignore").decode("ascii").strip()
    if not clean_token:
        return [], "FOOTBALL_DATA_API_KEY가 설정되지 않았습니다. Streamlit Secrets를 확인해 주세요."

    headers = {"X-Auth-Token": clean_token}
    url = f"{BASE_URL}/competitions/{league_code}/matches"
    try:
        resp = requests.get(url, headers=headers, timeout=15)
    except Exception as exc:
        return [], f"API 요청 오류: {exc}"

    if resp.status_code == 403:
        return [], "API 권한 오류(403): 토큰이나 리그 구독 권한을 확인해 주세요."
    if resp.status_code == 429:
        return [], "API 호출 한도 초과(429): 잠시 후 다시 시도해 주세요."
    if resp.status_code != 200:
        return [], f"API 호출 실패 (상태 코드 {resp.status_code})"

    payload = resp.json()
    matches = payload.get("matches", [])
    return matches if isinstance(matches, list) else [], None


def build_team_states(matches: list[dict]):
    elo = {}
    home_gf, home_ga, home_gp = {}, {}, {}
    away_gf, away_ga, away_gp = {}, {}, {}
    form = {}
    last_dt = {}

    finished = [
        m for m in matches
        if m.get("status") == "FINISHED"
        and (m.get("score") or {}).get("fullTime", {}).get("home") is not None
        and (m.get("score") or {}).get("fullTime", {}).get("away") is not None
    ]
    finished.sort(key=lambda m: m.get("utcDate", ""))
    total_finished = max(len(finished), 1)

    for idx, m in enumerate(finished):
        h = (m.get("homeTeam") or {}).get("name", "Home")
        a = (m.get("awayTeam") or {}).get("name", "Away")
        hs = int(m["score"]["fullTime"]["home"])
        as_ = int(m["score"]["fullTime"]["away"])
        dt = _parse_dt(m.get("utcDate", ""))

        # 최근 경기일수록 높은 가중치 (0.65 ~ 1.25)
        recency = 0.65 + 0.60 * ((idx + 1) / total_finished)

        for t in (h, a):
            elo.setdefault(t, 1500.0)
            home_gf.setdefault(t, 0.0)
            home_ga.setdefault(t, 0.0)
            home_gp.setdefault(t, 0)
            away_gf.setdefault(t, 0.0)
            away_ga.setdefault(t, 0.0)
            away_gp.setdefault(t, 0)
            form.setdefault(t, [])

        exp_h = 1.0 / (1.0 + 10.0 ** (-((elo[h] + 65.0) - elo[a]) / 400.0))
        if hs > as_:
            actual_h, h_pts, a_pts = 1.0, 3.0, 0.0
        elif hs == as_:
            actual_h, h_pts, a_pts = 0.5, 1.0, 1.0
        else:
            actual_h, h_pts, a_pts = 0.0, 0.0, 3.0

        margin_mult = 1.0 + 0.5 * math.log1p(abs(hs - as_))
        delta = (24.0 * margin_mult * recency) * (actual_h - exp_h)

        elo[h] += delta
        elo[a] -= delta

        home_gf[h] += hs * recency
        home_ga[h] += as_ * recency
        home_gp[h] += recency

        away_gf[a] += as_ * recency
        away_ga[a] += hs_ * recency
        away_gp[a] += recency

        form[h].append(h_pts * recency)
        form[a].append(a_pts * recency)

        if dt:
            last_dt[h] = dt
            last_dt[a] = dt

    states = {}
    all_teams = set(elo) | set(home_gp) | set(away_gp)
    for team in all_teams:
        h_den = max(home_gp.get(team, 0.0), 0.5)
        a_den = max(away_gp.get(team, 0.0), 0.5)
        recent = form.get(team, [])[-5:]
        form_idx = float(np.clip((sum(recent) / (len(recent) * 3.3)) if recent else 0.5, 0.0, 1.0))

        states[team] = {
            "elo": elo.get(team, 1500.0),
            "h_att": home_gf.get(team, 1.35 * h_den) / h_den,
            "h_def": home_ga.get(team, 1.25 * h_den) / h_den,
            "a_att": away_gf.get(team, 1.15 * a_den) / a_den,
            "a_def": away_ga.get(team, 1.45 * a_den) / a_den,
            "form": form_idx,
            "last_dt": last_dt.get(team),
        }
    return states, len(finished)


def rest_factor(team_state: dict, match_dt: datetime | None) -> tuple[float, float, float | None]:
    last = team_state.get("last_dt")
    if not last or not match_dt:
        return 0.0, 1.0, None
    days = (match_dt - last).total_seconds() / 86400.0
    if days < 0:
        return 0.0, 1.0, None
    if days < 3.0:
        return -35.0 * (3.0 - days), 0.90, round(days, 1)
    if days <= 8.0:
        return 10.0, 1.03, round(days, 1)
    return -12.0, 0.97, round(days, 1)


def sample_gamma_poisson(rng: np.random.Generator, lam: float, n_sims: int, overdisp: float = 0.18) -> np.ndarray:
    shape = max(0.5, lam / max(overdisp, 0.05))
    scale = lam / shape
    lam_sim = rng.gamma(shape=shape, scale=scale, size=n_sims)
    return rng.poisson(np.clip(lam_sim, 0.05, 6.0))


def top_scoreline(sim_h: np.ndarray, sim_a: np.ndarray) -> str:
    pairs = list(zip(sim_h.tolist(), sim_a.tolist()))
    if not pairs:
        return "-"
    counts = pd.Series(pairs).value_counts()
    (bh, ba), freq = counts.index[0], int(counts.iloc[0])
    pct = (freq / len(pairs)) * 100.0
    return f"{bh}-{ba} ({pct:.1f}%)"


def run_auto_simulation(upcoming: list[dict], states: dict, lineups_cache: dict) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    league_h_avg = float(np.mean([s["h_att"] for s in states.values()])) if states else 1.45
    league_a_avg = float(np.mean([s["a_att"] for s in states.values()])) if states else 1.20
    league_h_avg = max(0.8, min(2.4, league_h_avg))
    league_a_avg = max(0.7, min(2.2, league_a_avg))

    rows = []
    for m in upcoming:
        h = (m.get("homeTeam") or {}).get("name", "Home")
        a = (m.get("awayTeam") or {}).get("name", "Away")
        dt = _parse_dt(m.get("utcDate", ""))

        hs = states.get(
            h,
            {"elo": 1500.0, "h_att": league_h_avg, "h_def": league_a_avg, "a_att": league_a_avg, "a_def": league_h_avg, "form": 0.5},
        )
        as_ = states.get(
            a,
            {"elo": 1500.0, "h_att": league_h_avg, "h_def": league_a_avg, "a_att": league_a_avg, "a_def": league_h_avg, "form": 0.5},
        )

        h_rest_elo, h_rest_mult, h_days = rest_factor(hs, dt)
        a_rest_elo, a_rest_mult, a_days = rest_factor(as_, dt)

        h_form_elo = (hs["form"] - 0.5) * 95.0
        a_form_elo = (as_["form"] - 0.5) * 95.0

        h_sq_elo = DEFAULT_SQUAD_ELO.get(h, 0.0)
        a_sq_elo = DEFAULT_SQUAD_ELO.get(a, 0.0)

        match_key = f"{h} vs {a}"
        match_lineup = lineups_cache.get(match_key, {})
        h_att_mult, h_opp_def_mult, h_inj = lineup_strength_delta(match_lineup.get("home"))
        a_att_mult, a_opp_def_mult, a_inj = lineup_strength_delta(match_lineup.get("away"))

        h_lineup_elo = (h_att_mult - 1.0) * 180.0 - (h_opp_def_mult - 1.0) * 140.0
        a_lineup_elo = (a_att_mult - 1.0) * 180.0 - (a_opp_def_mult - 1.0) * 140.0

        h_eff_elo = hs["elo"] + 65.0 + h_rest_elo + h_form_elo + h_sq_elo + h_lineup_elo
        a_eff_elo = as_["elo"] + a_rest_elo + a_form_elo + a_sq_elo + a_lineup_elo

        elo_factor = math.exp((h_eff_elo - a_eff_elo) / 540.0)
        h_sq_mult = float(np.clip(1.0 + h_sq_elo / 400.0, 0.80, 1.20))
        a_sq_mult = float(np.clip(1.0 + a_sq_elo / 400.0, 0.80, 1.20))

        lam_h = max(
            0.25,
            min(
                4.5,
                league_h_avg
                * (hs["h_att"] / league_h_avg)
                * (as_["a_def"] / league_h_avg)
                * (elo_factor ** 0.45)
                * h_rest_mult
                * (0.90 + 0.22 * hs["form"])
                * h_sq_mult
                * h_att_mult
                * a_opp_def_mult,
            ),
        )
        lam_a = max(
            0.25,
            min(
                4.5,
                league_a_avg
                * (as_["a_att"] / league_a_avg)
                * (hs["h_def"] / league_a_avg)
                / (elo_factor ** 0.45)
                * a_rest_mult
                * (0.90 + 0.22 * as_["form"])
                * a_sq_mult
                * a_att_mult
                * h_opp_def_mult,
            ),
        )

        sim_h = sample_gamma_poisson(rng, lam_h, SIM_COUNT)
        sim_a = sample_gamma_poisson(rng, lam_a, SIM_COUNT)

        home_win = float(np.mean(sim_h > sim_a)) * 100.0
        draw = float(np.mean(sim_h == sim_a)) * 100.0
        away_win = float(np.mean(sim_h < sim_a)) * 100.0
        max_prob = max(home_win, draw, away_win)
        confidence = "높음" if max_prob >= 55 else ("보통" if max_prob >= 43 else "접전")

        rows.append(
            {
                "경기일시(KST)": _format_kst(m.get("utcDate", "")),
                "홈": h,
                "원정": a,
                "휴식(홈/원정)": f"{h_days if h_days is not None else '-'} / {a_days if a_days is not None else '-'}",
                "부상(홈/원정)": f"{h_inj} / {a_inj}",
                "홈승(%)": round(home_win, 1),
                "무(%)": round(draw, 1),
                "원정승(%)": round(away_win, 1),
                "기대득점(xG)": f"{lam_h:.2f} - {lam_a:.2f}",
                "최빈 스코어": top_scoreline(sim_h, sim_a),
                "신뢰도": confidence,
            }
        )

    return pd.DataFrame(rows)


st.set_page_config(page_title="AI 축구 승률 예측기", page_icon="⚽", layout="wide")
st.title("⚽ AI 축구 승률 예측기")

selected_league = st.selectbox("리그 선택", list(LEAGUES.keys()))
token = get_api_token()

with st.spinner("경기 데이터와 시뮬레이션을 계산하는 중..."):
    matches, err = fetch_all_matches(LEAGUES[selected_league], token)
    if err:
        st.warning(err)
        st.stop()

    states, finished_count = build_team_states(matches)
    lineups_cache = load_lineups_cache()

    now_utc = datetime.now(timezone.utc)
    upcoming = []
    for m in matches:
        if m.get("status") not in {"SCHEDULED", "TIMED", "IN_PLAY"}:
            continue
        dt = _parse_dt(m.get("utcDate", ""))
        if dt is None or dt >= now_utc - timedelta(hours=2):
            upcoming.append(m)

    upcoming.sort(key=lambda m: m.get("utcDate", ""))
    upcoming = upcoming[:10]

    if not upcoming:
        st.info("현재 예정된 경기가 없습니다.")
        st.stop()

    pred_df = run_auto_simulation(upcoming, states, lineups_cache)

lineup_status = "lineups_cache.json 반영됨" if lineups_cache else "라인업 캐시 없음(전적·기본 스쿼드만 반영)"
st.caption(f"종료 {finished_count}경기 반영 · {lineup_status} · KST 기준 · 고정 시드 {SIM_COUNT:,}회 시뮬레이션")
st.dataframe(pred_df, use_container_width=True)
