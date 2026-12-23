from datetime import datetime, timedelta, timezone
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import traceback
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="AI 축구 승률 예측기", page_icon="⚽", layout="centered")

BASE_URL = "https://api.football-data.org/v4"
SIM_COUNT = 20000
BACKTEST_SIM_COUNT = 2000
BACKTEST_WINDOW = 30
KST = timezone(timedelta(hours=9))
LOG_PATH = Path(__file__).resolve().parent / "predictions_log.csv"
BG_VIDEO_PATH = Path(__file__).resolve().parent / "bg_football.mp4"

# 네트워크 환경에 따라 차단될 수 있으므로 폴백 목록을 둠 (없으면 다크 피치 모션으로 자동 전환)
BG_VIDEO_URLS = [
    "https://assets.mixkit.co/videos/preview/mixkit-soccer-ball-on-the-grass-42874-large.mp4",
    "https://assets.mixkit.co/videos/preview/mixkit-player-kicking-a-soccer-ball-42878-large.mp4",
]

LEAGUES = {
    "프리미어리그 (PL)": "PL",
    "라리가 (PD)": "PD",
    "분데스리가 (BL1)": "BL1",
    "세리에 A (SA)": "SA",
    "리그 1 (FL1)": "FL1",
}

DEFAULT_SQUAD_ELO = {
    "Manchester City FC": 22.0,
    "Arsenal FC": 18.0,
    "Liverpool FC": 19.0,
    "Real Madrid CF": 24.0,
    "FC Barcelona": 20.0,
    "FC Bayern München": 22.0,
    "Inter Milan": 16.0,
    "Paris Saint-Germain FC": 18.0,
}

POS_WEIGHT = {"FW": 1.30, "MF": 1.15, "DF": 1.20, "GK": 1.20}

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@500;700;800&family=Noto+Sans+KR:wght@400;500;700&display=swap');

    .stApp {
        background: transparent !important;
        color: #f1f7ff;
        font-family: 'Noto Sans KR', 'Outfit', sans-serif;
    }

    header[data-testid="stHeader"] {
        background: rgba(5, 11, 20, 0.35) !important;
        backdrop-filter: blur(8px);
    }

    .bg-video-wrap {
        position: fixed;
        inset: 0;
        z-index: -2;
        overflow: hidden;
        background:
            radial-gradient(circle at 20% 20%, rgba(16, 185, 129, 0.28), transparent 42%),
            radial-gradient(circle at 82% 18%, rgba(34, 211, 238, 0.22), transparent 44%),
            linear-gradient(155deg, #040912 0%, #091826 55%, #040b14 100%);
    }

    .bg-video-wrap video {
        width: 100vw;
        height: 100vh;
        object-fit: cover;
        filter: saturate(1.25) contrast(1.08) brightness(0.55);
        transform: scale(1.04);
    }

    .bg-video-scrim {
        position: fixed;
        inset: 0;
        z-index: -1;
        pointer-events: none;
        background:
            radial-gradient(circle at 50% 0%, rgba(16, 185, 129, 0.16), transparent 55%),
            linear-gradient(180deg, rgba(4, 10, 18, 0.68) 0%, rgba(5, 12, 22, 0.82) 55%, rgba(3, 8, 15, 0.94) 100%);
    }

    .block-container {
        position: relative;
        z-index: 1;
        padding-top: 1.8rem;
        padding-bottom: 2.6rem;
        max-width: 820px;
    }

    .hero-card {
        position: relative;
        overflow: hidden;
        border-radius: 24px;
        padding: 26px 28px;
        margin-bottom: 18px;
        background: linear-gradient(135deg, rgba(8, 22, 34, 0.78), rgba(10, 38, 44, 0.66));
        border: 1px solid rgba(110, 231, 183, 0.34);
        box-shadow: 0 24px 60px rgba(0, 0, 0, 0.55), 0 0 0 1px rgba(255, 255, 255, 0.06) inset;
        backdrop-filter: blur(18px);
    }

    .hero-card::after {
        content: "";
        position: absolute;
        top: -50%;
        right: -20%;
        width: 280px;
        height: 280px;
        background: radial-gradient(circle, rgba(52, 211, 153, 0.25), transparent 70%);
        pointer-events: none;
    }

    .hero-tag {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: #a7f3d0;
        background: rgba(16, 185, 129, 0.2);
        border: 1px solid rgba(110, 231, 183, 0.4);
        margin-bottom: 10px;
    }

    .hero-title {
        margin: 0;
        font-size: 1.95rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        background: linear-gradient(95deg, #ffffff 0%, #6ee7b7 52%, #38bdf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-sub {
        margin: 6px 0 0 0;
        font-size: 0.92rem;
        color: rgba(226, 240, 255, 0.82);
    }

    .stat-strip {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 12px;
        margin: 14px 0 12px 0;
    }

    .stat-pill {
        border-radius: 18px;
        padding: 13px 15px;
        background: rgba(7, 17, 29, 0.72);
        border: 1px solid rgba(125, 211, 252, 0.22);
        backdrop-filter: blur(14px);
        box-shadow: 0 12px 28px rgba(0, 0, 0, 0.35);
    }

    .stat-label {
        font-size: 0.74rem;
        color: rgba(148, 163, 184, 0.95);
        margin-bottom: 3px;
    }

    .stat-value {
        font-size: 1.18rem;
        font-weight: 700;
        color: #f8fafc;
    }

    .conf-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin: 8px 0 12px 0;
    }

    .badge {
        display: inline-block;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        backdrop-filter: blur(10px);
    }

    .badge-high {
        color: #bbf7d0;
        background: rgba(16, 185, 129, 0.22);
        border: 1px solid rgba(52, 211, 153, 0.45);
    }

    .badge-mid {
        color: #bae6fd;
        background: rgba(14, 165, 233, 0.22);
        border: 1px solid rgba(56, 189, 248, 0.45);
    }

    .badge-low {
        color: #fde68a;
        background: rgba(245, 158, 11, 0.2);
        border: 1px solid rgba(251, 191, 36, 0.42);
    }

    div[data-testid="stSelectbox"] > div > div,
    div[data-testid="stDateInput"] > div > div {
        background: rgba(7, 17, 29, 0.78) !important;
        border: 1px solid rgba(110, 231, 183, 0.28) !important;
        border-radius: 15px !important;
        color: #f1f5f9 !important;
        backdrop-filter: blur(12px);
    }

    div[data-testid="stDataFrame"] {
        border-radius: 20px;
        overflow: hidden;
        border: 1px solid rgba(110, 231, 183, 0.28);
        background: rgba(7, 17, 29, 0.72);
        backdrop-filter: blur(16px);
        box-shadow: 0 22px 48px rgba(0, 0, 0, 0.5);
    }
</style>
"""


def render_video_background():
    sources_html = []
    if BG_VIDEO_PATH.exists() and BG_VIDEO_PATH.stat().st_size < 18_000_000:
        b64 = base64.b64encode(BG_VIDEO_PATH.read_bytes()).decode("ascii")
        sources_html.append(f'<source src="data:video/mp4;base64,{b64}" type="video/mp4">')
    for url in BG_VIDEO_URLS:
        sources_html.append(f'<source src="{url}" type="video/mp4">')

    st.markdown(
        f"""
        <div class="bg-video-wrap">
            <video autoplay muted loop playsinline poster="">
                {"".join(sources_html)}
            </video>
        </div>
        <div class="bg-video-scrim"></div>
        """,
        unsafe_allow_html=True,
    )


def get_api_token():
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


def _parse_dt(iso_str):
    if not iso_str:
        return None
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _to_kst(iso_str):
    dt = _parse_dt(iso_str)
    if not dt:
        return None
    return dt.astimezone(KST)


def _format_kst(iso_str):
    dt_kst = _to_kst(iso_str)
    if not dt_kst:
        return str(iso_str or "")
    return dt_kst.strftime("%Y-%m-%d %H:%M")


def _match_seed(match, home, away):
    raw_key = f"{match.get('id', '')}|{match.get('utcDate', '')}|{home}|{away}"
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def load_lineups_cache():
    path = Path(__file__).resolve().parent / "lineups_cache.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def lineup_strength_delta(lineup):
    if not lineup:
        return 1.0, 1.0, 0
    injured_count = sum(1 for p in lineup if p.get("injured"))
    starters = [p for p in lineup if p.get("starter") and not p.get("injured")]
    if len(starters) < 7:
        return 0.97, 1.03, injured_count

    att_scores, def_scores = [], []
    for p in starters:
        pos = str(p.get("pos", "MF")).upper()
        w = POS_WEIGHT.get(pos, 1.0)
        try:
            rating = float(p.get("rating", 7.0))
        except (TypeError, ValueError):
            rating = 7.0
        rel = (rating - 7.0) * 0.03 * w
        if pos in {"FW", "MF"}:
            att_scores.append(rel)
        if pos in {"DF", "GK", "MF"}:
            def_scores.append(rel)

    att_mult = float(np.clip(1.0 + (float(np.mean(att_scores)) if att_scores else 0.0), 0.88, 1.14))
    opp_concede_mult = float(np.clip(1.0 - (float(np.mean(def_scores)) if def_scores else 0.0) * 0.5, 0.86, 1.14))
    return att_mult, opp_concede_mult, injured_count


@st.cache_data(ttl=300, show_spinner=False)
def fetch_all_matches(league_code, token):
    if not token:
        return [], "FOOTBALL_DATA_API_KEY가 설정되지 않았습니다."
    headers = {"X-Auth-Token": token}
    url = f"{BASE_URL}/competitions/{league_code}/matches"
    try:
        resp = requests.get(url, headers=headers, timeout=15)
    except Exception as exc:
        return [], f"API 요청 오류: {exc}"

    if resp.status_code == 403:
        return [], "API 권한 오류(403): 토큰이나 리그 권한을 확인해 주세요."
    if resp.status_code == 429:
        return [], "API 호출 한도 초과(429): 잠시 후 다시 시도해 주세요."
    if resp.status_code != 200:
        return [], f"API 호출 실패 (상태 코드 {resp.status_code})"

    payload = resp.json()
    matches = payload.get("matches", [])
    return matches if isinstance(matches, list) else [], None


def _finished_matches_sorted(matches):
    finished = [
        m
        for m in matches
        if m.get("status") == "FINISHED"
        and (m.get("score") or {}).get("fullTime", {}).get("home") is not None
        and (m.get("score") or {}).get("fullTime", {}).get("away") is not None
    ]
    finished.sort(key=lambda m: m.get("utcDate", ""))
    return finished


def build_team_states(matches):
    elo, home_gf, home_ga, home_gp = {}, {}, {}, {}
    away_gf, away_ga, away_gp = {}, {}, {}
    raw_gp, form, last_dt = {}, {}, {}

    finished = _finished_matches_sorted(matches)
    total_finished = max(len(finished), 1)

    for idx, m in enumerate(finished):
        h = (m.get("homeTeam") or {}).get("name", "Home")
        a = (m.get("awayTeam") or {}).get("name", "Away")
        hs = int(m["score"]["fullTime"]["home"])
        as_ = int(m["score"]["fullTime"]["away"])
        dt = _parse_dt(m.get("utcDate", ""))
        recency = 0.70 + 0.45 * ((idx + 1) / total_finished)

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

        exp_h = 1.0 / (1.0 + 10.0 ** (-((elo[h] + 50.0) - elo[a]) / 400.0))
        if hs > as_:
            actual_h, h_pts, a_pts = 1.0, 3.0, 0.0
        elif hs == as_:
            actual_h, h_pts, a_pts = 0.5, 1.0, 1.0
        else:
            actual_h, h_pts, a_pts = 0.0, 0.0, 3.0

        margin_mult = 1.0 + 0.25 * math.log1p(abs(hs - as_))
        delta = (18.0 * margin_mult * recency) * (actual_h - exp_h)
        elo[h] += delta
        elo[a] -= delta

        opp_a_str = float(np.clip(elo[a] / 1500.0, 0.88, 1.15))
        opp_h_str = float(np.clip(elo[h] / 1500.0, 0.88, 1.15))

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
        shrink = gp_n / (gp_n + 10.0)
        h_den = max(home_gp.get(team, 0.0), 0.5)
        a_den = max(away_gp.get(team, 0.0), 0.5)
        recent = form.get(team, [])[-5:]
        form_idx = float(np.clip((sum(recent) / (len(recent) * 3.3)) if recent else 0.5, 0.0, 1.0))

        states[team] = {
            "elo": elo.get(team, 1500.0),
            "h_att": shrink * (home_gf.get(team, league_h_att * h_den) / h_den) + (1.0 - shrink) * league_h_att,
            "h_def": shrink * (home_ga.get(team, league_a_att * h_den) / h_den) + (1.0 - shrink) * league_a_att,
            "a_att": shrink * (away_gf.get(team, league_a_att * a_den) / a_den) + (1.0 - shrink) * league_a_att,
            "a_def": shrink * (away_ga.get(team, league_h_att * a_den) / h_den) + (1.0 - shrink) * league_h_att,
            "form": form_idx,
            "last_dt": last_dt.get(team),
        }
    return states, len(finished), league_h_att, league_a_att


def rest_factor(team_state, match_dt):
    last = team_state.get("last_dt")
    if not last or not match_dt:
        return 0.0, 1.0
    days = (match_dt - last).total_seconds() / 86400.0
    if days < 0:
        return 0.0, 1.0
    if days < 3.0:
        return -20.0 * (3.0 - days), 0.94
    if days <= 8.0:
        return 6.0, 1.02
    return -8.0, 0.98


def calibrate_probs(probs, temp=1.08, draw_boost=0.03):
    p_h, p_d, p_a = [max(float(p), 1e-6) for p in probs]
    scaled = [p ** (1.0 / temp) for p in (p_h, p_d, p_a)]
    total = sum(scaled)
    sh, sd, sa = [x / total for x in scaled]
    sd = min(sd + draw_boost, 0.38)
    rem = max(1.0 - sd, 1e-6)
    denom = max(sh + sa, 1e-6)
    return [sh / denom * rem, sd, sa / denom * rem]


def sample_dixon_coles_gamma_poisson(rng, lam_h, lam_a, n_sims, rho=-0.04, overdisp=0.14):
    shape_h = max(0.8, lam_h / max(overdisp, 0.05))
    shape_a = max(0.8, lam_a / max(overdisp, 0.05))
    lh = rng.gamma(shape=shape_h, scale=lam_h / shape_h, size=n_sims)
    la = rng.gamma(shape=shape_a, scale=lam_a / shape_a, size=n_sims)
    sh = rng.poisson(np.clip(lh, 0.05, 6.0))
    sa = rng.poisson(np.clip(la, 0.05, 6.0))

    tau = np.ones(n_sims, dtype=np.float64)
    tau[(sh == 0) & (sa == 0)] = max(0.3, 1.0 - lam_h * lam_a * rho)
    tau[(sh == 1) & (sa == 0)] = max(0.3, 1.0 + lam_a * rho)
    tau[(sh == 0) & (sa == 1)] = max(0.3, 1.0 + lam_h * rho)
    tau[(sh == 1) & (sa == 1)] = max(0.3, 1.0 - rho)

    weights = tau / np.sum(tau)
    idx = rng.choice(n_sims, size=n_sims, replace=True, p=weights)
    fh, fa = sh[idx], sa[idx]
    return fh, fa, calibrate_probs([float(np.mean(fh > fa)), float(np.mean(fh == fa)), float(np.mean(fh < fa))])


def top_scoreline(sim_h, sim_a):
    keys = sim_h * 100 + sim_a
    uniq, counts = np.unique(keys, return_counts=True)
    best_key = int(uniq[int(np.argmax(counts))])
    return f"{best_key // 100}-{best_key % 100}"


def evaluate_confidence(p_h, p_d, p_a):
    ordered = sorted([p_h, p_d, p_a], reverse=True)
    top_p, second_p = ordered[0], ordered[1]
    margin = top_p - second_p
    if top_p >= 0.52 or (top_p >= 0.44 and margin >= 0.10):
        conf = "높음"
    elif top_p >= 0.37 or margin >= 0.05:
        conf = "보통"
    else:
        conf = "낮음"
    return top_p, conf, margin


def predict_single_match(match, states, league_h_att, league_a_att, lineups_cache, n_sims):
    h = (match.get("homeTeam") or {}).get("name", "Home")
    a = (match.get("awayTeam") or {}).get("name", "Away")
    dt = _parse_dt(match.get("utcDate", ""))
    kickoff_kst = _format_kst(match.get("utcDate", ""))
    rng = np.random.default_rng(_match_seed(match, h, a))

    default_state = {
        "elo": 1500.0,
        "h_att": league_h_att,
        "h_def": league_a_att,
        "a_att": league_a_att,
        "a_def": league_h_att,
        "form": 0.5,
    }
    hs = states.get(h, default_state)
    as_ = states.get(a, default_state)

    h_rest_elo, h_rest_mult = rest_factor(hs, dt)
    a_rest_elo, a_rest_mult = rest_factor(as_, dt)

    h_form_elo = (hs["form"] - 0.5) * 55.0
    a_form_elo = (as_["form"] - 0.5) * 55.0
    h_sq_elo = DEFAULT_SQUAD_ELO.get(h, 0.0)
    a_sq_elo = DEFAULT_SQUAD_ELO.get(a, 0.0)

    match_lineup = lineups_cache.get(f"{h} vs {a}", {})
    h_att_mult, h_opp_def_mult, _ = lineup_strength_delta(match_lineup.get("home"))
    a_att_mult, a_opp_def_mult, _ = lineup_strength_delta(match_lineup.get("away"))

    h_eff_elo = hs["elo"] + 50.0 + h_rest_elo + h_form_elo + h_sq_elo
    a_eff_elo = as_["elo"] + a_rest_elo + a_form_elo + a_sq_elo
    elo_factor = math.exp((h_eff_elo - a_eff_elo) / 560.0)

    lam_h = max(
        0.30,
        min(
            4.2,
            league_h_att
            * (hs["h_att"] / max(league_h_att, 0.5))
            * (as_["a_def"] / max(league_h_att, 0.5))
            * (elo_factor ** 0.35)
            * h_rest_mult
            * h_att_mult
            * a_opp_def_mult,
        ),
    )
    lam_a = max(
        0.30,
        min(
            4.2,
            league_a_att
            * (as_["a_att"] / max(league_a_att, 0.5))
            * (hs["h_def"] / max(league_a_att, 0.5))
            / (elo_factor ** 0.35)
            * a_rest_mult
            * a_att_mult
            * h_opp_def_mult,
        ),
    )

    sim_h, sim_a, probs = sample_dixon_coles_gamma_poisson(rng, lam_h, lam_a, n_sims)
    p_h, p_d, p_a = probs
    top_p, conf, margin = evaluate_confidence(p_h, p_d, p_a)

    status = match.get("status", "")
    ft = (match.get("score") or {}).get("fullTime") or {}
    actual_score = (
        f"{ft['home']}-{ft['away']}"
        if status == "FINISHED" and ft.get("home") is not None and ft.get("away") is not None
        else "-"
    )

    return {
        "match_id": str(match.get("id", f"{kickoff_kst}_{h}_{a}")),
        "일시(KST)": kickoff_kst,
        "경기": f"{h} vs {a}",
        "예상 스코어": top_scoreline(sim_h, sim_a),
        "승률(%)": round(top_p * 100.0, 1),
        "신뢰도": conf,
        "실제": actual_score,
        "margin": margin,
        "p_h": p_h,
        "p_d": p_d,
        "p_a": p_a,
    }


def persist_predictions(league_code, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df["league"] = league_code
    df["match_id"] = df["match_id"].astype(str)
    df["logged_at_kst"] = datetime.now(KST).strftime("%Y-%m-%d %H:%M")

    if LOG_PATH.exists():
        try:
            old = pd.read_csv(LOG_PATH, dtype={"match_id": str})
            df = pd.concat([old, df], ignore_index=True).drop_duplicates(subset=["match_id"], keep="last")
        except Exception:
            pass
    try:
        df.to_csv(LOG_PATH, index=False, encoding="utf-8-sig")
    except Exception:
        pass


@st.cache_data(ttl=600, show_spinner=False)
def evaluate_backtest_summary(league_code, token):
    matches, err = fetch_all_matches(league_code, token)
    if err:
        return None
    finished = _finished_matches_sorted(matches)
    if len(finished) < 22:
        return None

    start_idx = max(16, len(finished) - BACKTEST_WINDOW)
    hits, briers, losses = [], [], []
    for i in range(start_idx, len(finished)):
        states, _, lh, la = build_team_states(finished[:i])
        pred = predict_single_match(finished[i], states, lh, la, {}, BACKTEST_SIM_COUNT)
        ph, pd_, pa = pred["p_h"], pred["p_d"], pred["p_a"]
        pred_out = "H" if ph >= pd_ and ph >= pa else ("D" if pd_ >= pa else "A")

        ft = finished[i]["score"]["fullTime"]
        hs, fa = int(ft["home"]), int(ft["away"])
        act_out = "H" if hs > fa else ("D" if hs == fa else "A")

        yh, yd, ya = (1.0, 0.0, 0.0) if act_out == "H" else ((0.0, 1.0, 0.0) if act_out == "D" else (0.0, 0.0, 1.0))
        briers.append(((ph - yh) ** 2 + (pd_ - yd) ** 2 + (pa - ya) ** 2) / 3.0)
        p_act = ph if act_out == "H" else (pd_ if act_out == "D" else pa)
        losses.append(-math.log(max(p_act, 1e-6)))
        hits.append(1 if pred_out == act_out else 0)

    if not hits:
        return None
    return {
        "n": len(hits),
        "acc": float(np.mean(hits)) * 100.0,
        "brier": float(np.mean(briers)),
        "log_loss": float(np.mean(losses)),
    }


def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    render_video_background()
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-tag">LIVE PITCH ENGINE · 20K SIM</div>
            <h1 class="hero-title">⚽ AI 축구 승률 예측기</h1>
            <p class="hero-sub">선택한 KST 날짜의 경기를 자동 분석하고 결과만 깔끔하게 보여줍니다.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    selected_league = col1.selectbox("리그 선택", list(LEAGUES.keys()))
    today_kst = datetime.now(KST).date()
    target_date = col2.date_input("경기 날짜 (KST)", value=today_kst)

    league_code = LEAGUES[selected_league]
    token = get_api_token()

    try:
        with st.spinner("선택한 날짜의 경기 시뮬레이션 중..."):
            matches, err = fetch_all_matches(league_code, token)
            if err:
                st.warning(err)
                return

            states, _, lh_att, la_att = build_team_states(matches)
            lineups_cache = load_lineups_cache()

            day_matches = [
                m
                for m in matches
                if (dt_kst := _to_kst(m.get("utcDate", ""))) is not None and dt_kst.date() == target_date
            ]
            day_matches.sort(key=lambda m: m.get("utcDate", ""))

            if not day_matches:
                upcoming_dates = sorted(
                    {
                        dt_kst.date()
                        for m in matches
                        if m.get("status") in {"SCHEDULED", "TIMED", "IN_PLAY"}
                        and (dt_kst := _to_kst(m.get("utcDate", ""))) is not None
                        and dt_kst.date() >= today_kst
                    }
                )[:5]
                hint = ", ".join(d.strftime("%Y-%m-%d") for d in upcoming_dates)
                msg = f"{target_date.strftime('%Y-%m-%d')} (KST)에 예정/진행된 경기가 없습니다."
                if hint:
                    msg += f" 가까운 일정: {hint}"
                st.info(msg)
                return

            preds = [predict_single_match(m, states, lh_att, la_att, lineups_cache, SIM_COUNT) for m in day_matches]
            persist_predictions(
                league_code,
                [
                    {
                        "match_id": p["match_id"],
                        "kickoff_kst": p["일시(KST)"],
                        "home": p["경기"].split(" vs ")[0],
                        "away": p["경기"].split(" vs ")[1],
                        "p_home": p["p_h"],
                        "p_draw": p["p_d"],
                        "p_away": p["p_a"],
                    }
                    for p in preds
                ],
            )

            high_n = sum(1 for p in preds if p["신뢰도"] == "높음")
            mid_n = sum(1 for p in preds if p["신뢰도"] == "보통")
            low_n = sum(1 for p in preds if p["신뢰도"] == "낮음")
            avg_prob = float(np.mean([p["승률(%)"] for p in preds])) if preds else 0.0
            bt = evaluate_backtest_summary(league_code, token)

        st.markdown(
            f"""
            <div class="stat-strip">
                <div class="stat-pill">
                    <div class="stat-label">선택 날짜 경기</div>
                    <div class="stat-value">{len(preds)}경기</div>
                </div>
                <div class="stat-pill">
                    <div class="stat-label">평균 최고 승률</div>
                    <div class="stat-value">{avg_prob:.1f}%</div>
                </div>
                <div class="stat-pill">
                    <div class="stat-label">주력 / 보통</div>
                    <div class="stat-value">{high_n} / {mid_n}</div>
                </div>
            </div>
            <div class="conf-row">
                <span class="badge badge-high">신뢰도 높음 {high_n}</span>
                <span class="badge badge-mid">신뢰도 보통 {mid_n}</span>
                <span class="badge badge-low">신뢰도 낮음 {low_n}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        board = pd.DataFrame(
            [
                {
                    "일시(KST)": p["일시(KST)"],
                    "경기": p["경기"],
                    "예상 스코어": p["예상 스코어"],
                    "승률(%)": p["승률(%)"],
                    "신뢰도": p["신뢰도"],
                    "실제": p["실제"],
                }
                for p in preds
            ]
        )
        st.dataframe(board, use_container_width=True, hide_index=True)

        if bt:
            st.caption(
                f"자동 롤링 검증({bt['n']}경기): 적중률 {bt['acc']:.1f}% · "
                f"Brier {bt['brier']:.4f} · Log Loss {bt['log_loss']:.4f}"
            )

    except Exception:
        st.error("실행 중 오류가 발생했습니다.")
        st.code(traceback.format_exc())


if __name__ == "__main__":
    main()
