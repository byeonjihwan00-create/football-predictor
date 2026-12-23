from datetime import datetime, timedelta, timezone
import hashlib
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
BACKTEST_SIM_COUNT = 2000
BACKTEST_WINDOW = 30
KST = timezone(timedelta(hours=9))
LOG_PATH = Path(__file__).resolve().parent / "predictions_log.csv"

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
    return dt.astimezone(KST).strftime("%Y-%m-%d %H:%M")


def _match_seed(match: dict, home: str, away: str) -> int:
    raw_key = f"{match.get('id', '')}|{match.get('utcDate', '')}|{home}|{away}"
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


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


def _finished_matches_sorted(matches: list[dict]) -> list[dict]:
    finished = [
        m
        for m in matches
        if m.get("status") == "FINISHED"
        and (m.get("score") or {}).get("fullTime", {}).get("home") is not None
        and (m.get("score") or {}).get("fullTime", {}).get("away") is not None
    ]
    finished.sort(key=lambda m: m.get("utcDate", ""))
    return finished


def build_team_states(matches: list[dict]):
    elo = {}
    home_gf, home_ga, home_gp = {}, {}, {}
    away_gf, away_ga, away_gp = {}, {}, {}
    raw_gp = {}
    form = {}
    last_dt = {}

    finished = _finished_matches_sorted(matches)
    total_finished = max(len(finished), 1)

    for idx, m in enumerate(finished):
        h = (m.get("homeTeam") or {}).get("name", "Home")
        a = (m.get("awayTeam") or {}).get("name", "Away")
        hs = int(m["score"]["fullTime"]["home"])
        as_ = int(m["score"]["fullTime"]["away"])
        dt = _parse_dt(m.get("utcDate", ""))
        recency = 0.65 + 0.60 * ((idx + 1) / total_finished)

        for t in (h, a):
            elo.setdefault(t, 1500.0)
            home_gf.setdefault(t, 0.0)
            home_ga.setdefault(t, 0.0)
            home_gp.setdefault(t, 0.0)
            away_gf.setdefault(t, 0.0)
            away_ga.setdefault(t, 0.0)
            away_gp.setdefault(t, 0.0)
            raw_gp[t] = raw_gp.get(t, 0) + 1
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

        opp_a_str = float(np.clip(elo[a] / 1500.0, 0.85, 1.20))
        opp_h_str = float(np.clip(elo[h] / 1500.0, 0.85, 1.20))

        home_gf[h] += (hs / opp_a_str) * recency
        home_ga[h] += (as_ * opp_a_str) * recency
        home_gp[h] += recency

        away_gf[a] += (as_ / opp_h_str) * recency
        away_ga[a] += (hs * opp_h_str) * recency
        away_gp[a] += recency

        form[h].append(h_pts * recency)
        form[a].append(a_pts * recency)

        if dt:
            last_dt[h] = dt
            last_dt[a] = dt

    league_h_att = float(np.mean([home_gf[t] / max(home_gp[t], 0.5) for t in home_gp])) if home_gp else 1.45
    league_a_att = float(np.mean([away_gf[t] / max(away_gp[t], 0.5) for t in away_gp])) if away_gp else 1.20

    states = {}
    for team in set(elo) | set(raw_gp):
        gp_n = raw_gp.get(team, 0)
        shrink = gp_n / (gp_n + 6.0)

        h_den = max(home_gp.get(team, 0.0), 0.5)
        a_den = max(away_gp.get(team, 0.0), 0.5)

        h_att_raw = home_gf.get(team, league_h_att * h_den) / h_den
        h_def_raw = home_ga.get(team, league_a_att * h_den) / h_den
        a_att_raw = away_gf.get(team, league_a_att * a_den) / a_den
        a_def_raw = away_ga.get(team, league_h_att * a_den) / a_den

        recent = form.get(team, [])[-5:]
        form_idx = float(np.clip((sum(recent) / (len(recent) * 3.3)) if recent else 0.5, 0.0, 1.0))

        states[team] = {
            "elo": elo.get(team, 1500.0),
            "h_att": shrink * h_att_raw + (1.0 - shrink) * league_h_att,
            "h_def": shrink * h_def_raw + (1.0 - shrink) * league_a_att,
            "a_att": shrink * a_att_raw + (1.0 - shrink) * league_a_att,
            "a_def": shrink * a_def_raw + (1.0 - shrink) * league_h_att,
            "form": form_idx,
            "gp": gp_n,
            "last_dt": last_dt.get(team),
        }
    return states, len(finished), league_h_att, league_a_att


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


def sample_dixon_coles_gamma_poisson(
    rng: np.random.Generator,
    lam_h: float,
def sample_dixon_coles_gamma_poisson(
    rng: np.random.Generator,
    lam_h: float,
    lam_a: float,
    n_sims: int,
    rho: float = -0.06,
    overdisp: float = 0.18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
