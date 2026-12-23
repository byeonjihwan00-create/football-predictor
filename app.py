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


def build_team_states(matches: list[dict]):
    elo = {}
    home_gf, home_ga, home_gp = {}, {}, {}
    away_gf, away_ga, away_gp = {}, {}, {}
    raw_gp = {}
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
    lam_a: float,
    n_sims: int,
    rho: float = -0.06,
    overdisp: float = 0.18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    shape_h = max(0.5, lam_h / max(overdisp, 0.05))
    shape_a = max(0.5, lam_a / max(overdisp, 0.05))
    lh = rng.gamma(shape=shape_h, scale=lam_h / shape_h, size=n_sims)
    la = rng.gamma(shape=shape_a, scale=lam_a / shape_a, size=n_sims)
    sh = rng.poisson(np.clip(lh, 0.05, 6.0))
    sa = rng.poisson(np.clip(la, 0.05, 6.0))

    tau = np.ones(n_sims, dtype=np.float64)
    m00 = (sh == 0) & (sa == 0)
    m10 = (sh == 1) & (sa == 0)
    m01 = (sh == 0) & (sa == 1)
    m11 = (sh == 1) & (sa == 1)
    tau[m00] = max(0.2, 1.0 - lam_h * lam_a * rho)
    tau[m10] = max(0.2, 1.0 + lam_a * rho)
    tau[m01] = max(0.2, 1.0 + lam_h * rho)
    tau[m11] = max(0.2, 1.0 - rho)

    weights = tau / np.sum(tau)
    idx = rng.choice(n_sims, size=n_sims, replace=True, p=weights)
    fh, fa = sh[idx], sa[idx]

    p_h = float(np.mean(fh > fa))
    p_d = float(np.mean(fh == fa))
    p_a = float(np.mean(fh < fa))
    p_o25 = float(np.mean((fh + fa) >= 3)) * 100.0
    p_btts = float(np.mean((fh > 0) & (fa > 0))) * 100.0
    return fh, fa, np.array([p_h, p_d, p_a]), np.array([p_o25, p_btts]), tau


def top_scoreline(sim_h: np.ndarray, sim_a: np.ndarray) -> str:
    pairs = list(zip(sim_h.tolist(), sim_a.tolist()))
    if not pairs:
        return "-"
    counts = pd.Series(pairs).value_counts()
    (bh, ba), freq = counts.index[0], int(counts.iloc[0])
    return f"{bh}-{ba} ({freq / len(pairs) * 100:.1f}%)"


def confidence_label(probs: list[float]) -> str:
    clipped = [max(p, 1e-9) for p in probs]
    entropy = -sum(p * math.log(p) for p in clipped) / math.log(3.0)
    max_p = max(probs)
    if max_p >= 0.56 and entropy <= 0.82:
        return "높음"
    if max_p >= 0.43 and entropy <= 0.94:
        return "보통"
    return "접전/이변주의"


def persist_predictions(league_code: str, rows: list[dict]) -> pd.DataFrame:
    new_df = pd.DataFrame(rows)
    if new_df.empty:
        return pd.DataFrame()
    new_df["league"] = league_code
    new_df["logged_at_kst"] = datetime.now(KST).strftime("%Y-%m-%d %H:%M")

    if LOG_PATH.exists():
        try:
            old_df = pd.read_csv(LOG_PATH)
            combined = pd.concat([old_df, new_df], ignore_index=True)
        except Exception:
            combined = new_df
    else:
        combined = new_df

    combined = combined.drop_duplicates(subset=["match_id"], keep="last")
    try:
        combined.to_csv(LOG_PATH, index=False, encoding="utf-8-sig")
    except Exception:
        pass
    return combined


def build_backtest_report(matches: list[dict], log_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    if log_df.empty:
        return pd.DataFrame(), {}

    actual_map = {}
    for m in matches:
        if m.get("status") != "FINISHED":
            continue
        ft = (m.get("score") or {}).get("fullTime") or {}
        if ft.get("home") is None or ft.get("away") is None:
            continue
        hs, fa = int(ft["home"]), int(ft["away"])
        outcome = "H" if hs > fa else ("D" if hs == fa else "A")
        actual_map[str(m.get("id"))] = (f"{hs}-{fa}", outcome)

    if not actual_map:
        return pd.DataFrame(), {}

    eval_rows = []
    brier_scores, log_losses, hits = [], [], []
    for _, r in log_df.iterrows():
        mid = str(r.get("match_id", ""))
        if mid not in actual_map:
            continue
        actual_score, actual_out = actual_map[mid]
        ph = float(r.get("p_home", 0.33))
        pd_ = float(r.get("p_draw", 0.33))
        pa = float(r.get("p_away", 0.34))
        pred_out = "H" if ph >= pd_ and ph >= pa else ("D" if pd_ >= pa else "A")

        yh, yd, ya = (1.0, 0.0, 0.0) if actual_out == "H" else ((0.0, 1.0, 0.0) if actual_out == "D" else (0.0, 0.0, 1.0))
        brier = ((ph - yh) ** 2 + (pd_ - yd) ** 2 + (pa - ya) ** 2) / 3.0
        p_actual = ph if actual_out == "H" else (pd_ if actual_out == "D" else pa)
        logloss = -math.log(max(p_actual, 1e-6))
        hit = 1 if pred_out == actual_out else 0

        brier_scores.append(brier)
        log_losses.append(logloss)
        hits.append(hit)
        eval_rows.append(
            {
                "경기일시(KST)": r.get("kickoff_kst", ""),
                "홈": r.get("home", ""),
                "원정": r.get("away", ""),
                "예측(H/D/A)": f"{ph*100:.1f}% / {pd_*100:.1f}% / {pa*100:.1f}%",
                "예측결과": pred_out,
                "실제결과": actual_out,
                "실제스코어": actual_score,
                "적중": "O" if hit else "X",
            }
        )

    if not eval_rows:
        return pd.DataFrame(), {}

    metrics = {
        "evaluated": len(eval_rows),
        "accuracy": float(np.mean(hits)) * 100.0,
        "brier": float(np.mean(brier_scores)),
        "log_loss": float(np.mean(log_losses)),
    }
    return pd.DataFrame(eval_rows), metrics


def run_auto_simulation(upcoming: list[dict], states: dict, league_h_att: float, league_a_att: float, lineups_cache: dict):
    display_rows = []
    log_rows = []

    for m in upcoming:
        h = (m.get("homeTeam") or {}).get("name", "Home")
        a = (m.get("awayTeam") or {}).get("name", "Away")
        dt = _parse_dt(m.get("utcDate", ""))
        kickoff_kst = _format_kst(m.get("utcDate", ""))
        seed = _match_seed(m, h, a)
        rng = np.random.default_rng(seed)

        hs = states.get(
            h,
            {"elo": 1500.0, "h_att": league_h_att, "h_def": league_a_att, "a_att": league_a_att, "a_def": league_h_att, "form": 0.5, "gp": 0},
        )
        as_ = states.get(
            a,
            {"elo": 1500.0, "h_att": league_h_att, "h_def": league_a_att, "a_att": league_a_att, "a_def": league_h_att, "form": 0.5, "gp": 0},
        )

        h_rest_elo, h_rest_mult, h_days = rest_factor(hs, dt)
        a_rest_elo, a_rest_mult, a_days = rest_factor(as_, dt)

        h_form_elo = (hs["form"] - 0.5) * 95.0
        a_form_elo = (as_["form"] - 0.5) * 95.0

        h_sq_elo = DEFAULT_SQUAD_ELO.get(h, 0.0)
        a_sq_elo = DEFAULT_SQUAD_ELO.get(a, 0.0)

        match_lineup = lineups_cache.get(f"{h} vs {a}", {})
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
                league_h_att
                * (hs["h_att"] / max(league_h_att, 0.5))
                * (as_["a_def"] / max(league_h_att, 0.5))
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
                league_a_att
                * (as_["a_att"] / max(league_a_att, 0.5))
                * (hs["h_def"] / max(league_a_att, 0.5))
                / (elo_factor ** 0.45)
                * a_rest_mult
                * (0.90 + 0.22 * as_["form"])
                * a_sq_mult
                * a_att_mult
                * h_opp_def_mult,
            ),
        )

        sim_h, sim_a, probs, extra, _ = sample_dixon_coles_gamma_poisson(rng, lam_h, lam_a, SIM_COUNT)
        p_h, p_d, p_a = float(probs[0]), float(probs[1]), float(probs[2])
        p_o25, p_btts = float(extra[0]), float(extra[1])

        xpts_h = p_h * 3.0 + p_d * 1.0
        xpts_a = p_a * 3.0 + p_d * 1.0
        conf = confidence_label([p_h, p_d, p_a])

        display_rows.append(
            {
                "경기일시(KST)": kickoff_kst,
                "홈": h,
                "원정": a,
                "휴식(홈/원정)": f"{h_days if h_days is not None else '-'} / {a_days if a_days is not None else '-'}",
                "부상(홈/원정)": f"{h_inj} / {a_inj}",
                "홈승(%)": round(p_h * 100.0, 1),
                "무(%)": round(p_d * 100.0, 1),
                "원정승(%)": round(p_a * 100.0, 1),
                "xG": f"{lam_h:.2f} - {lam_a:.2f}",
                "xPTS": f"{xpts_h:.2f} - {xpts_a:.2f}",
                "O2.5(%)": round(p_o25, 1),
                "BTTS(%)": round(p_btts, 1),
                "최빈스코어": top_scoreline(sim_h, sim_a),
                "신뢰도": conf,
            }
        )

        log_rows.append(
            {
                "match_id": str(m.get("id", f"{kickoff_kst}_{h}_{a}")),
                "kickoff_kst": kickoff_kst,
                "home": h,
                "away": a,
                "p_home": p_h,
                "p_draw": p_d,
                "p_away": p_a,
            }
        )

    return pd.DataFrame(display_rows), log_rows


st.set_page_config(page_title="AI 축구 승률 예측기", page_icon="⚽", layout="centered")
st.title("⚽ AI 축구 승률 예측기")

selected_league = st.selectbox("리그 선택", list(LEAGUES.keys()))
token = get_api_token()

with st.spinner("20,000회 시뮬레이션 계산 중..."):
    matches, err = fetch_all_matches(LEAGUES[selected_league], token)
    if err:
        st.warning(err)
        st.stop()

    states, finished_count, league_h_att, league_a_att = build_team_states(matches)
    lineups_cache = load_lineups_cache()

    now_utc = datetime.now(timezone.utc)
    upcoming = [
        m for m in matches
        if m.get("status") in {"SCHEDULED", "TIMED", "IN_PLAY"}
        and ((dt := _parse_dt(m.get("utcDate", ""))) is None or dt >= now_utc - timedelta(hours=2))
    ]
    upcoming.sort(key=lambda m: m.get("utcDate", ""))
    upcoming = upcoming[:12]

    if not upcoming:
        st.info("현재 예정된 경기가 없습니다.")
        st.stop()

    pred_df, log_rows = run_auto_simulation(upcoming, states, league_h_att, league_a_att, lineups_cache)
    log_df = persist_predictions(LEAGUES[selected_league], log_rows)

score_board = pd.DataFrame(
    {
        "일시(KST)": pred_df["경기일시(KST)"],
        "경기": pred_df["홈"] + " vs " + pred_df["원정"],
        "예상 스코어": pred_df["최빈스코어"],
    }
)
st.dataframe(score_board, use_container_width=True, hide_index=True)

b1, b2, b3 = st.columns(3)
show_detail = b1.button("상세 분석 열기", use_container_width=True)
show_backtest = b2.button("백테스트 열기", use_container_width=True)
with b3:
    if not log_df.empty:
        st.download_button(
            "로그 CSV 저장",
            data=log_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="predictions_log.csv",
            mime="text/csv",
            use_container_width=True,
        )

if "active_panel" not in st.session_state:
    st.session_state.active_panel = None
if show_detail:
    st.session_state.active_panel = "detail"
elif show_backtest:
    st.session_state.active_panel = "backtest"

if st.session_state.active_panel == "detail":
    labels = [f"{r['경기일시(KST)']} | {r['홈']} vs {r['원정']}" for _, r in pred_df.iterrows()]
    idx = st.selectbox("경기 선택", range(len(labels)), format_func=lambda i: labels[i])
    row = pred_df.iloc[idx]

    c1, c2, c3 = st.columns(3)
    c1.metric("홈승", f"{row['홈승(%)']}%")
    c2.metric("무승부", f"{row['무(%)']}%")
    c3.metric("원정승", f"{row['원정승(%)']}%")

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("xG", row["xG"])
    d2.metric("xPTS", row["xPTS"])
    d3.metric("O2.5", f"{row['O2.5(%)']}%")
    d4.metric("BTTS", f"{row['BTTS(%)']}%")
    st.caption(
        f"신뢰도: {row['신뢰도']} · 휴식(홈/원정): {row['휴식(홈/원정)']}일 · "
        f"부상(홈/원정): {row['부상(홈/원정)']} · 종료 {finished_count}경기 반영"
    )

elif st.session_state.active_panel == "backtest":
    bt_df, metrics = build_backtest_report(matches, log_df)
    if not metrics:
        st.info("아직 종료된 경기와 매칭된 예측 로그가 없습니다.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("채점 경기", f"{metrics['evaluated']}")
        m2.metric("적중률", f"{metrics['accuracy']:.1f}%")
        m3.metric("Brier Score", f"{metrics['brier']:.4f}")
        m4.metric("Log Loss", f"{metrics['log_loss']:.4f}")
        st.dataframe(bt_df, use_container_width=True, hide_index=True)
