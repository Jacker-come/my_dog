"""Regression checks for the V35 stage gate."""

from m3.scripts.v35_stages import advance, select


def check():
    prior = {
        "qualified": True,
        "score": 10,
        "directions": [1, 1, 1, 1],
        "coverage": 4,
        "drift": 20,
        "yaw": 7,
        "roll": 3,
        "stairs": 4,
        "target": False,
    }
    assert advance(prior, "probe")
    assert not advance(dict(prior, directions=[0, 0, 0, 0], coverage=0), "probe")
    assert not advance(dict(prior, directions=[4, 4, 0, 4], coverage=12), "probe")
    assert not select([("early", prior)], "medium", prior)
    better = dict(prior, directions=[2] * 4, coverage=8)
    assert advance(better, "medium", prior)
    assert not advance(dict(better, drift=30), "medium", prior)
    assert not advance(better, "verify", prior)
    full = dict(prior, directions=[4] * 4, coverage=16)
    assert not advance(full, "integrate", better)
    assert not advance(full, "long", better)
    assert advance(dict(full, target=True), "integrate", better)
    print(
        "PASS no promotion on missing directions, stale models, regressions or unmet final targets"
    )


if __name__ == "__main__":
    check()
