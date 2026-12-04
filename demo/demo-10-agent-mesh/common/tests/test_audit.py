import json

from superbp_common.audit import HashChainAudit


def test_append_and_verify_chain(tmp_path):
    audit = HashChainAudit(tmp_path / "audit.jsonl")
    assert len(audit) == 0
    audit.append(actor="agent-1", action="tool.call", decision="allow", details={"tool": "t"})
    audit.append(actor="agent-1", action="tool.call", decision="require_approval")
    result = audit.verify()
    assert result["valid"] is True
    assert result["length"] == 2


def test_chain_persists_across_instances(tmp_path):
    path = tmp_path / "audit.jsonl"
    audit = HashChainAudit(path)
    audit.append(actor="a", action="x", decision="allow")
    audit.append(actor="b", action="y", decision="deny")

    reloaded = HashChainAudit(path)
    assert len(reloaded) == 2
    assert reloaded.verify()["valid"] is True
    assert reloaded.records()[0].seq == 1
    assert reloaded.records()[1].prev_hash == reloaded.records()[0].hash


def test_tampering_is_detected(tmp_path):
    path = tmp_path / "audit.jsonl"
    audit = HashChainAudit(path)
    audit.append(actor="a", action="x", decision="allow")
    audit.append(actor="b", action="y", decision="deny")
    audit.append(actor="c", action="z", decision="allow")

    # tamper with the second record's decision
    lines = path.read_text().strip().split("\n")
    record = json.loads(lines[1])
    record["decision"] = "allow"  # was deny
    lines[1] = json.dumps(record, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n")

    result = HashChainAudit(path).verify()
    assert result["valid"] is False
    assert result["first_bad_seq"] == 2


def test_corrupt_tail_is_truncated_but_interior_corruption_fails(tmp_path):
    path = tmp_path / "audit.jsonl"
    audit = HashChainAudit(path)
    audit.append(actor="a", action="x", decision="allow")
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"seq": 2, "truncated"')
    reloaded = HashChainAudit(path)
    assert len(reloaded) == 1
    assert reloaded.verify()["valid"] is True
    assert "truncated" not in path.read_text()

    # an interior corrupt line is not silently dropped
    path.write_text(path.read_text() + "not-json\n" + path.read_text(), encoding="utf-8")
    try:
        HashChainAudit(path)
    except ValueError as exc:
        assert "corrupt audit line" in str(exc)
    else:
        raise AssertionError("interior corruption must raise")


def test_records_limit_returns_most_recent(tmp_path):
    audit = HashChainAudit(tmp_path / "audit.jsonl")
    for i in range(5):
        audit.append(actor="a", action=f"act-{i}", decision="allow")
    recs = audit.records(limit=2)
    assert [r.action for r in recs] == ["act-3", "act-4"]
