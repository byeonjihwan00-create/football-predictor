from datetime import datetime, timedelta, timezone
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


def _format_kst(iso_str):
    dt = _parse_dt(iso_str)
    if not dt:
        return str(iso_str or "")
    return dt.astimezone(KST).strftime("%Y-%m-%d %H:%M")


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
    opp_concede_mult = float(np.clip(1.0 - (float(np.mean(def_scores)) if def_scores else 0.0) * 0.6, 0.82, 1.18))
    return att_mult, opp_concede_mult, injured_count


@st.cache_data(ttl=300, show_spinner=False)
def fetch_all_matches(league_code, token):
    if not token:
        return [], "FOOTBALL_DATA_API_KEY가 설정되지 않았습니다. Streamlit Secrets를 확인해 주세요."
    headers = {"X-Auth-Token": token}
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
    away_gf, away_ga, away_gp = {}, {}, {}, {}
    raw_gp, form, last_dt = {}, {}, {}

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

        delta = (24.0 * (1.0 + 0.5 * math.log1p(abs(hs - as_))) * recency) * (actual_h - exp_h)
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
        recent = form.get(team, [])[-5:]
        form_idx = float(np.clip((sum(recent) / (len(recent) * 3.3)) if recent else 0.5, 0.0, 1.0))

        states[team] = {
            "elo": elo.get(team, 1500.0),
            "h_att": shrink * (home_gf.get(team, league_h_att * h_den) / h_den) + (1.0 - shrink) * league_h_att,
            "h_def": shrink * (home_ga.get(team, league_a_att * h_den) / h_den) + (1.0 - shrink) * league_a_att,
            "a_att": shrink * (away_gf.get(team, league_a_att * a_den) / a_den) + (1.0 - shrink) * league_a_att,
            "a_def": shrink * (away_ga.get(team, league_h_att * a_den) / a_den) + (1.0 - shrink) * league_h_att,
            "form": form_idx,
            "gp": gp_n,
            "last_dt": last_dt.get(team),
        }
    return states, len(finished), league_h_att, league_a_att


def rest_factor(team_state, match_dt):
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


def sample_dixon_coles_gamma_poisson(rng, lam_h, lam_a, n_sims, rho=-0.06, overdisp=0.18):
    shape_h = max(0.5, lam_h / max(overdisp, 0.05))
    shape_a = max(0.5, lam_a / max(overdisp, 0.05))
    lh = rng.gamma(shape=shape_h, scale=lam_h / shape_h, size=n_sims)
    la = rng.gamma(shape=shape_a, scale=lam_a / shape_a, size=n_sims)
    sh = rng.poisson(np.clip(lh, 0.05, 6.0))
    sa = rng.poisson(np.clip(la, 0.05, 6.0))

    tau = np.ones(n_sims, dtype=np.float64)
    tau[(sh == 0) & (sa == 0)] = max(0.2, 1.0 - lam_h * lam_a * rho)
    tau[(sh == 1) & (sa == 0)] = max(0.2, 1.0 + lam_a * rho)
    tau[(sh == 0) & (sa == 1)] = max(0.2, 1.0 + lam_h * rho)
    tau[(sh == 1) & (sa == 1)] = max(0.2, 1.0 - rho)

    weights = tau / np.sum(tau)
    idx = rng.choice(n_sims, size=n_sims, replace=True, p=weights)
    fh, fa = sh[idx], sa[idx]

    p_h = float(np.mean(fh > fa))
    p_d = float(np.mean(fh == fa))
    p_a = float(np.mean(fh < fa))
    p_o25 = float(np.mean((fh + fa) >= 3)) * 100.0
    p_btts = float(np.mean((fh > 0) & (fa > 0))) * 100.0
    return fh, fa, [p_h, p_d, p_a], [p_o25, p_btts]


def confidence_label(probs):
    clipped = [max(p, 1e-9) for p in probs]
    entropy = -sum(p * math.log(p) for p in clipped) / math.log(3.0)
    max_p = max(probs)
    if max_p >= 0.56 and entropy <= 0.82:
        return "높음"
    if max_p >= 0.43 and entropy <= 0.94:
        return "보통"
    return "접전/이변주의"


def top_scoreline(sim_h, sim_a):
    keys = sim_h * 100 + sim_a
    uniq, counts = np.unique(keys, return_counts=True)
    best_key = int(uniq[int(np.argmax(counts))])
    best_freq = float(np.max(counts)) / max(len(sim_h), 1) * 100.0
    return f"{best_key // 100}-{best_key % 100} ({best_freq:.1f}%)"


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
        "gp": 0,
    }
    hs = states.get(h, default_state)
    as_ = states.get(a, default_state)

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

    sim_h, sim_a, probs, extra = sample_dixon_coles_gamma_poisson(rng, lam_h, lam_a, n_sims)
    p_h, p_d, p_a = probs
    p_o25, p_btts = extra

    return {
        "match_id": str(match.get("id", f"{kickoff_kst}_{h}_{a}")),
        "일시(KST)": kickoff_kst,
        "홈": h,
        "원정": a,
        "경기": f"{h} vs {a}",
        "예상 스코어": top_scoreline(sim_h, sim_a),
        "p_h": p_h,
        "p_d": p_d,
        "p_a": p_a,
        "xG": f"{lam_h:.2f} - {lam_a:.2f}",
        "xPTS": f"{p_h * 3.0 + p_d:.2f} - {p_a * 3.0 + p_d:.2f}",
        "O2.5(%)": round(p_o25, 1),
        "BTTS(%)": round(p_btts, 1),
        "휴식": f"{h_days if h_days is not None else '-'} / {a_days if a_days is not None else '-'}",
        "부상": f"{h_inj} / {a_inj}",
        "신뢰도": confidence_label(probs),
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
def run_rolling_backtest(league_code, token, window=BACKTEST_WINDOW):
    matches, err = fetch_all_matches(league_code, token)
    if err:
        return pd.DataFrame(), {}

    finished = _finished_matches_sorted(matches)
    if len(finished) < 12:
        return pd.DataFrame(), {}

    start_idx = max(8, len(finished) - window)
    eval_rows = []
    brier_scores, log_losses, hits = [], [], []

    for i in range(start_idx, len(finished)):
        history = finished[:i]
        target = finished[i]
        states, _, league_h_att, league_a_att = build_team_states(history)
        pred = predict_single_match(target, states, league_h_att, league_a_att, {}, BACKTEST_SIM_COUNT)

        ph, pd_, pa = pred["p_h"], pred["p_d"], pred["p_a"]
        pred_out = "H" if ph >= pd_ and ph >= pa else ("D" if pd_ >= pa else "A")

        ft = target["score"]["fullTime"]
        hs, fa = int(ft["home"]), int(ft["away"])
        actual_out = "H" if hs > fa else ("D" if hs == fa else "A")

        yh, yd, ya = (1.0, 0.0, 0.0) if actual_out == "H" else ((0.0, 1.0, 0.0) if actual_out == "D" else (0.0, 0.0, 1.0))
        brier_scores.append(((ph - yh) ** 2 + (pd_ - yd) ** 2 + (pa - ya) ** 2) / 3.0)
        p_actual = ph if actual_out == "H" else (pd_ if actual_out == "D" else pa)
        log_losses.append(-math.log(max(p_actual, 1e-6)))
        hit = 1 if pred_out == actual_out else 0
        hits.append(hit)

        eval_rows.append(
            {
                "일시(KST)": pred["일시(KST)"],
                "경기": pred["경기"],
                "예측": pred_out,
                "실제": actual_out,
                "스코어": f"{hs}-{fa}",
                "적중": "O" if hit else "X",
            }
        )

    if not eval_rows:
        return pd.DataFrame(), {}

    return pd.DataFrame(eval_rows), {
        "evaluated": len(eval_rows),
        "accuracy": float(np.mean(hits)) * 100.0,
        "brier": float(np.mean(brier_scores)),
        "log_loss": float(np.mean(log_losses)),
    }


def main():
    st.title("⚽ AI 축구 승률 예측기")

    selected_league = st.selectbox("리그 선택", list(LEAGUES.keys()))
    league_code = LEAGUES[selected_league]
    token = get_api_token()

    try:
        with st.spinner("20,000회 시뮬레이션 계산 중..."):
            matches, err = fetch_all_matches(league_code, token)
            if err:
                st.warning(err)
                return

            states, finished_count, league_h_att, league_a_att = build_team_states(matches)
            lineups_cache = load_lineups_cache()

            now_utc = datetime.now(timezone.utc)
            upcoming = [
                m
                for m in matches
                if m.get("status") in {"SCHEDULED", "TIMED", "IN_PLAY"}
                and ((dt := _parse_dt(m.get("utcDate", ""))) is None or dt >= now_utc - timedelta(hours=2))
            ]
            upcoming.sort(key=lambda m: m.get("utcDate", ""))
            upcoming = upcoming[:12]

            if not upcoming:
                finished_list = _finished_matches_sorted(matches)
                last_kst = _format_kst(finished_list[-1].get("utcDate", "")) if finished_list else "-"
                st.info(f"현재 예정된 경기가 없습니다. (종료 {len(finished_list)}경기 · 최근 경기: {last_kst} KST)")
                return

            preds = [
                predict_single_match(m, states, league_h_att, league_a_att, lineups_cache, SIM_COUNT)
                for m in upcoming
            ]
            persist_predictions(
                league_code,
                [
                    {
                        "match_id": p["match_id"],
                        "kickoff_kst": p["일시(KST)"],
                        "home": p["홈"],
                        "away": p["원정"],
                        "p_home": p["p_h"],
                        "p_draw": p["p_d"],
                        "p_away": p["p_a"],
                    }
                    for p in preds
                ],
            )

        score_board = pd.DataFrame(
            [{"일시(KST)": p["일시(KST)"], "경기": p["경기"], "예상 스코어": p["예상 스코어"]} for p in preds]
        )
        st.dataframe(score_board, use_container_width=True, hide_index=True)

        if "active_panel" not in st.session_state:
            st.session_state.active_panel = None

        b1, b2 = st.columns(2)
        if b1.button("상세 분석 열기/닫기", use_container_width=True):
            st.session_state.active_panel = None if st.session_state.active_panel == "detail" else "detail"
        if b2.button("백테스트 열기/닫기", use_container_width=True):
            st.session_state.active_panel = None if st.session_state.active_panel == "backtest" else "backtest"

        if st.session_state.active_panel == "detail":
            idx = st.selectbox(
                "경기 선택",
                range(len(preds)),
                format_func=lambda i: f"{preds[i]['일시(KST)']} | {preds[i]['경기']}",
            )
            p = preds[idx]

            c1, c2, c3 = st.columns(3)
            c1.metric("홈승", f"{p['p_h'] * 100:.1f}%")
            c2.metric("무승부", f"{p['p_d'] * 100:.1f}%")
            c3.metric("원정승", f"{p['p_a'] * 100:.1f}%")

            d1, d2, d3, d4 = st.columns(4)
            d1.metric("xG", p["xG"])
            d2.metric("xPTS", p["xPTS"])
            d3.metric("O2.5", f"{p['O2.5(%)']}%")
            d4.metric("BTTS", f"{p['BTTS(%)']}%")
            st.caption(
                f"신뢰도: {p['신뢰도']} · 휴식(홈/원정): {p['휴식']}일 · "
                f"부상(홈/원정): {p['부상']} · 종료 {finished_count}경기 반영"
            )

        elif st.session_state.active_panel == "backtest":
            with st.spinner("최근 종료 경기 롤링 백테스트 계산 중..."):
                bt_df, metrics = run_rolling_backtest(league_code, token, BACKTEST_WINDOW)

            if not metrics:
                st.info("백테스트를 계산할 만큼 종료된 경기 데이터가 충분하지 않습니다.")
            else:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("채점 경기", f"{metrics['evaluated']}")
                m2.metric("적중률", f"{metrics['accuracy']:.1f}%")
                m3.metric("Brier Score", f"{metrics['brier']:.4f}")
                m4.metric("Log Loss", f"{metrics['log_loss']:.4f}")
                st.dataframe(bt_df, use_container_width=True, hide_index=True)

    except Exception:
        st.error("실행 중 오류가 발생했습니다.")
        st.code(traceback.format_exc())


if __name__ == "__main__":
    main()
