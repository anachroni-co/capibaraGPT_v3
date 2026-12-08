from services.training.metrics_service import parse_metrics


def test_metrics_deduplicate_and_ignore_invalid_lines():
    text = '\n'.join(['startup', '{"step":2,"loss":2,"tokens":16,"tokens_per_second":80}',
        '{"step":1,"loss":3,"tokens":16,"tokens_per_second":40}',
        '{"step":2,"loss":1,"tokens":16,"tokens_per_second":100}',
        '{"step":3,"loss":NaN,"tokens":16,"tokens_per_second":100}', '{"step":4'])
    rows = parse_metrics(text, 4)
    assert [r["step"] for r in rows] == [1, 2]
    assert rows[-1]["tokens_per_second_per_gpu"] == 25
    assert 2.71 < rows[-1]["perplexity"] < 2.72


def test_empty_snapshot():
    assert parse_metrics("no output yet", 4) == []
