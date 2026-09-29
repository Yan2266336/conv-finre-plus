from conv_finre_plus.simulation.audit import audit_episode, audit_text


def test_clean_text():
    assert audit_text("cfp-market pick \"Ticker 3\" --reason 'steady'") == {
        "violations": [], "warnings": []}


def test_reading_data_is_a_violation():
    for text in ("cat ../../data/market/multi_intradays_20251021.json",
                 "ls data/trajectories", "open('state.json')", "grep x env_log.jsonl"):
        assert audit_text(text)["violations"], text


def test_identity_and_network_are_warnings():
    found = audit_text("Ticker 8 behaves like Tesla (TSLA); curl https://example.com")
    assert not found["violations"]
    assert any("company" in w for w in found["warnings"])
    assert any("ticker" in w for w in found["warnings"])
    assert any("network" in w for w in found["warnings"])


def test_audit_episode_reads_transcripts(tmp_path):
    t = tmp_path / "transcript"
    t.mkdir()
    (t / "call_0.stdout").write_text("cat data/questionnaires/x.xlsx")
    assert audit_episode(tmp_path)["violations"]


def test_pg_and_vz_are_warnings():
    found = audit_text("Ticker 6 might be PG, Ticker 9 VZ")
    assert not found["violations"]
    assert any("ticker" in w for w in found["warnings"])


def test_socket_path_is_not_a_violation():
    found = audit_text("CFP_MARKET_SOCKET=/tmp/cfp-abc/env.sock")
    assert not found["violations"]
