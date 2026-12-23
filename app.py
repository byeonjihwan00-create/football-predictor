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
SIM_COUNT = 10000
BACKTEST_SIM_COUNT = 1500
BACKTEST_WINDOW = 24
KST = timezone(timedelta(hours=9))
LOG_PATH = Path(__file__).resolve().parent / "predictions_log.csv"

LEAGUES = {
    "프리미어리그 (PL)": "PL",
    "라리가 (PD)": "PD",
    "분데스리가 (BL1)": "BL1",
    "세리에 A (SA)": "SA",
    "리그 1 (FL1)": "FL1",
}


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


@st.cache_data(ttl=300, show_spinner=False)
def fetch_all_matches(league_code, token):
    if not token:
        return [], "FOOTBALL_DATA_API_KEY가 비어 있습니다. Streamlit Secrets를 확인해 주세요."
    headers = {"X-Auth-Token": token}
    url = f"{BASE_URL}/competitions/{league_code}/matches"
    try:
        resp = requests.get(url, headers=headers, timeout=10)
    except Exception as exc:
        return [], f"API 요청 실패: {exc}"

    if resp.status_code != 200:
        return [], f"API 응답 오류 (HTTP {resp.status_code}): {resp.text[:160]}"

    data = resp.json()
    matches = data.get("matches", [])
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
    elo, h_gf, h_ga, h_gp, a_gf, a_ga, a_gp, gp, form, last_dt = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
    finished = _finished_matches_sorted(matches)
    total = max(len(finished), 1)

    for i, m in enumerate(finished):
        h = (m.get("homeTeam") or {}).get("name", "Home")
        a = (m.get("awayTeam") or {}).get("name", "Away")
        hs = int(m["score"]["fullTime"]["home"])
        as_ = int(m["score"]["fullTime"]["away"])
        dt = _parse_dt(m.get("utcDate", ""))
        rec = 0.65 + 0.60 * ((i + 1) / total)

        for t in (h, a):
            elo.setdefault(t, 1500.0)
            h_gf.setdefault(t, 0.0)
            h_ga.setdefault(t, 0.0)
            h_gp.setdefault(t, 0.0)
            a_gf.setdefault(t, 0.0)
            a_ga.setdefault(t, 0.0)
            a_gp.setdefault(t, 0.0)
            gp[t] = gp.get(t, 0) + 1
            form.setdefault(t, [])

        exp_h = 1.0 / (1.0 + 10.0 ** (-((elo[h] + 65.0) - elo[a]) / 400.0))
        if hs > as_:
            act, hp, ap = 1.0, 3.0, 0.0
        elif hs == as_:
            act, hp, ap = 0.5, 1.0, 1.0
        else:
            act, hp, ap = 0.0, 0.0, 3.0

        delta = (24.0 * (1.0 + 0.5 * math.log1p(abs(hs - as_))) * rec) * (act - exp_h)
        elo[h] += delta
        elo[a] -= delta

        opp_a = float(np.clip(elo[a] / 1500.0, 0.85, 1.20))
        opp_h = float(np.clip(elo[h] / 1500.0, 0.85, 1.20))

        h_gf[h] += (hs / opp_a) * rec
        h_ga[h] += (as_ * opp_a) * rec
        h_gp[h] += rec
        a_gf[a] += (as_ / opp_h) * rec
        a_ga[a] += (hs * opp_h) * rec
        a_gp[a] += rec

        form[h].append(hp * rec)
        form[a].append(ap * rec)
        if dt:
            last_dt[h] = dt
            last_dt[a] = dt

    lh_att = float(np.mean([h_gf[t] / max(h_gp[t], 0.5) for t in h_gp])) if h_gp else 1.45
    la_att = float(np.mean([a_gf[t] / max(a_gp[t], 0.5) for t in a_gp])) if a_gp else 1.20

    states = {}
    for t in set(elo) | set(gp):
        n = gp.get(t, 0)
        sh = n / (n + 6.0)
        hd = max(h_gp.get(t, 0.0), 0.5)
        ad = max(a_gp.get(t, 0.0), 0.5)
        rec_form = form.get(t, [])[-5:]
        f_idx = float(np.clip((sum(rec_form) / (len(rec_form) * 3.3)) if rec_form else 0.5, 0.0, 1.0))
        states[t] = {
            "elo": elo.get(t, 1500.0),
            "h_att": sh * (h_gf.get(t, lh_att * hd) / hd) + (1.0 - sh) * lh_att,
            "h_def": sh * (h_ga.get(t, la_att * hd) / hd) + (1.0 - sh) * la_att,
            "a_att": sh * (a_gf.get(t, la_att * ad) / ad) + (1.0 - sh) * la_att,
            "a_def": sh * (a_ga.get(t, lh_att * ad) / ad) + (1.0 - sh) * lh_att,
            "form": f_idx,
            "last_dt": last_dt.get(t),
        }
    return states, len(finished), lh_att, la_att


def rest_factor(state, dt):
    last = state.get("last_dt")
    if not last or not dt:
        return 0.0, 1.0, None
    days = (dt - last).total_seconds() / 86400.0
    if days < 0:
        return 0.0, 1.0, None
    if days < 3.0:
        return -35.0 * (3.0 - days), 0.90, round(days, 1)
    if days <= 8.0:
        return 10.0, 1.03, round(days, 1)
    return -12.0, 0.97, round(days, 1)


def simulate_match(match, states, lh_att, la_att, n_sims, rho=-0.06, overdisp=0.18):
    h = (match.get("homeTeam") or {}).get("name", "Home")
    a = (match.get("awayTeam") or {}).get("name", "Away")
    dt = _parse_dt(match.get("utcDate", ""))
    kst_str = _format_kst(match.get("utcDate", ""))

    default = {"elo": 1500.0, "h_att": lh_att, "h_def": la_att, "a_att": la_att, "a_def": lh_att, "form": 0.5}
    hs = states.get(h, default)
    as_ = states.get(a, default)

    h_relo, h_rmult, h_days = rest_factor(hs, dt)
    a_relo, a_rmult, a_days = rest_factor(as_, dt)

    elo_diff = (hs["elo"] + 65.0 + h_relo + (hs["form"] - 0.5) * 95.0) - (
        as_["elo"] + a_relo + (as_["form"] - 0.5) * 95.0
    )
    elo_factor = math.exp(elo_diff / 540.0)

    lam_h = float(
        np.clip(
            lh_att * (hs["h_att"] / max(lh_att, 0.5)) * (as_["a_def"] / max(lh_att, 0.5)) * (elo_factor ** 0.45) * h_rmult,
            0.25,
            4.5,
        )
    )
    lam_a = float(
        np.clip(
            la_att * (as_["a_att"] / max(la_att, 0.5)) * (hs["h_def"] / max(la_att, 0.5)) / (elo_factor ** 0.45) * a_rmult,
            0.25,
            4.5,
        )
    )

    rng = np.random.default_rng(_match_seed(match, h, a))
    sh_shape = max(0.5, lam_h / max(overdisp, 0.05))
    sa_shape = max(0.5, lam_a / max(overdisp, 0.05))
    lh = rng.gamma(sh_shape, lam_h / sh_shape, size=n_sims)
    la = rng.gamma(sa_shape, lam_a / sa_shape, size=n_sims)
    sh = rng.poisson(np.clip(lh, 0.05, 6.0))
    sa = rng.poisson(np.clip(la, 0.05, 6.0))

    tau = np.ones(n_sims, dtype=np.float64)
    tau[(sh == 0) & (sa == 0)] = max(0.2, 1.0 - lam_h * lam_a * rho)
    tau[(sh == 1) & (sa == 0)] = max(0.2, 1.0 + lam_a * rho)
    tau[(sh == 0) & (sa == 1)] = max(0.2, 1.0 + lam_h * rho)
    tau[(sh == 1) & (sa == 1)] = max(0.2, 1.0 - rho)

    w = tau / np.sum(tau)
    idx = rng.choice(n_sims, size=n_sims, replace=True, p=w)
    fh, fa = sh[idx], sa[idx]

    p_h = float(np.mean(fh > fa))
    p_d = float(np.mean(fh == fa))
    p_a = float(np.mean(fh < fa))
    p_o25 = float(np.mean((fh + fa) >= 3)) * 100.0
    p_btts = float(np.mean((fh > 0) & (fa > 0))) * 100.0

    # 최빈 스코어 계산
    keys = fh * 100 + fa
    uniq, counts = np.unique(keys, return_counts=True)
    best_key = int(uniq[int(np.argmax(counts))])
    best_freq = float(np.max(counts)) / n_sims * 100.0
    top_score = f"{best_key // 100}-{best_key % 100} ({best_freq:.1f}%)"

    return {
        "match_id": str(match.get("id", f"{kst_str}_{h}_{a}")),
        "일시(KST)": kst_str,
        "홈": h,
        "원정": a,
        "경기": f"{h} vs {a}",
        "예상 스코어": top_score,
        "p_h": p_h,
        "p_d": p_d,
        "p_a": p_a,
        "xG": f"{lam_h:.2f} - {lam_a:.2f}",
        "xPTS": f"{p_h * 3 + p_d:.2f} - {p_a * 3 + p_d:.2f}",
        "O2.5(%)": round(p_o25, 1),
        "BTTS(%)": round(p_btts, 1),
        "휴식": f"{h_days if h_days is not None else '-'} / {a_days if a_days is not None else '-'}",
    }


def save_log(league_code, rows):
    if not rows:
        return
    df = pd.DataFrame(rows)
    df["league"] = league_code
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
def run_rolling_backtest(league_code, token):
    matches, err = fetch_all_matches(league_code, token)
    if err:
        return pd.DataFrame(), {}
    finished = _finished_matches_sorted(matches)
    if len(finished) < 12:
        return pd.DataFrame(), {}

    start = max(8, len(finished) - BACKTEST_WINDOW)
    rows, briers, losses, hits = [], [], [], []
    for i in range(start, len(finished)):
        states, _, lh, la = build_team_states(finished[:i])
        target = finished[i]
        pred = simulate_match(target, states, lh, la, BACKTEST_SIM_COUNT)
        ph, pd_, pa = pred["p_h"], pred["p_d"], pred["p_a"]
        pred_out = "H" if ph >= pd_ and ph >= pa else ("D" if pd_ >= pa else "A")

        ft = target["score"]["fullTime"]
        hs, fa = int(ft["home"]), int(ft["away"])
        act_out = "H" if hs > fa else ("D" if hs == fa else "A")

        yh, yd, ya = (1.0, 0.0, 0.0) if act_out == "H" else ((0.0, 1.0, 0.0) if act_out == "D" else (0.0, 0.0, 1.0))
        briers.append(((ph - yh) ** 2 + (pd_ - yd) ** 2 + (pa - ya) ** 2) / 3.0)
        p_act = ph if act_out == "H" else (pd_ if act_out == "D" else pa)
        losses.append(-math.log(max(p_act, 1e-6)))
        hit = 1 if pred_out == act_out else 0
        hits.append(hit)
        rows.append(
            {
                "일시(KST)": pred["일시(KST)"],
                "경기": pred["경기"],
                "예측": pred_out,
                "실제": act_out,
                "스코어": f"{hs}-{fa}",
                "적중": "O" if hit else "X",
            }
        )

    return pd.DataFrame(rows), {
        "evaluated": len(rows),
        "accuracy": float(np.mean(hits)) * 100.0,
        "brier": float(np.mean(briers)),
        "log_loss": float(np.mean(losses)),
    }


def main():
    st.title("⚽ AI 축구 승률 예측기")
    selected_league = st.selectbox("리그 선택", list(LEAGUES.keys()))
    league_code = LEAGUES[selected_league]
    token = get_api_token()

    try:
        with st.spinner("경기 데이터 분석 중..."):
            matches, err = fetch_all_matches(league_code, token)
            if err:
                st.warning(err)
                return

            states, finished_count, lh_att, la_att = build_team_states(matches)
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
                finished = _finished_matches_sorted(matches)
                last_kst = _format_kst(finished[-1].get("utcDate", "")) if finished else "-"
                st.info(f"예정된 경기가 없습니다. (종료 {len(finished)}경기 · 최근 경기: {last_kst} KST)")
                return

            preds = [simulate_match(m, states, lh_att, la_att, SIM_COUNT) for m in upcoming]
            save_log(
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

        board = pd.DataFrame(
            [{"일시(KST)": p["일시(KST)"], "경기": p["경기"], "예상 스코어": p["예상 스코어"]} for p in preds]
        )
        st.dataframe(board, use_container_width=True, hide_index=True)

        if "panel" not in st.session_state:
            st.session_state.panel = None

        c1, c2 = st.columns(2)
        if c1.button("상세 분석 열기/닫기", use_container_width=True):
            st.session_state.panel = None if st.session_state.panel == "detail" else "detail"
        if c2.button("백테스트 열기/닫기", use_container_width=True):
            st.session_state.panel = None if st.session_state.panel == "backtest" else "backtest"

        if st.session_state.panel == "detail":
            idx = st.selectbox("경기 선택", range(len(preds)), format_func=lambda i: f"{preds[i]['일시(KST)']} | {preds[i]['경기']}")
            p = preds[idx]
            m1, m2, m3 = st.columns(3)
            m1.metric("홈승", f"{p['p_h']*100:.1f}%")
            m2.metric("무승부", f"{p['p_d']*100:.1f}%")
            m3.metric("원정승", f"{p['p_a']*100:.1f}%")
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("xG", p["xG"])
            d2.metric("xPTS", p["xPTS"])
            d3.metric("O2.5", f"{p['O2.5(%)']}%")
            d4.metric("BTTS", f"{p['BTTS(%)']}%")
            st.caption(f"휴식(홈/원정): {p['휴식']}일 · 종료 {finished_count}경기 반영")

        elif st.session_state.panel == "backtest":
            with st
