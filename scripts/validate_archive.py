"""Check final archive structure and actual bracket progression (no network calls)."""
import json
from pathlib import Path

d = json.loads((Path(__file__).resolve().parents[1] / "data/predictions.json").read_text())
assert d["archive"] and d["champion"] == "Spain"
b = d["bracket"]
rounds = [b["r32"], b["r16"], b["qf"], b["sf"], [b["final"]]]
assert [len(r) for r in rounds] == [16, 8, 4, 2, 1]
all_matches = sum(rounds, []) + [b["bronze"]]
assert {m["id"] for m in all_matches} == set(range(73, 105))
for m in all_matches:
    assert m["status"] in {"FT", "AET", "PENS"} and len(m["score"]) == 2
    assert not ({"predicted", "pHome", "pAway", "detail"} & m.keys())
    a, z = m.get("pens", m["score"])
    assert a != z and m["winner"] == (m["home"] if a > z else m["away"])
for prev, curr in zip(rounds, rounds[1:]):
    for i, match in enumerate(curr):
        assert {prev[i*2]["winner"], prev[i*2+1]["winner"]} == {match["home"], match["away"]}
assert b["final"]["score"] == [1, 0] and b["final"]["status"] == "AET"
assert len(d["group_matches"]) == 72
assert len(d["standings"]) == 12
assert all(len(rows)==4 and all(r["mp"]==3 for r in rows) for rows in d["standings"].values())
assert sum(r["qualified"] for rows in d["standings"].values() for r in rows)==32
assert all(f["generated_at"] < "2026-07-19T19:00:00" for f in d["historical_forecasts"])
print("Verified 32 knockout results, 72 group matches, bracket progression and dated forecast separation.")
