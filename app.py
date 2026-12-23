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

# 1. 기본 화면: 날짜 + 경기 + 스코어만 표시
score_board = pd.DataFrame(
    {
        "일시(KST)": pred_df["경기일시(KST)"],
        "경기": pred_df["홈"] + " vs " + pred_df["원정"],
        "예상 스코어": pred_df["최빈스코어"],
    }
)
st.dataframe(score_board, use_container_width=True, hide_index=True)

# 2. 필요한 정보는 버튼으로만 열기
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
