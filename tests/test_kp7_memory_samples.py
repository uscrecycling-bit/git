from scripts.kp7_live_window_benchmark import memory_growth_trend, memory_samples_5m


def test_memory_samples_are_named_and_aligned_to_five_minute_marks():
    rows = [
        (0.0, 120.0, 30.0, 15.0),
        (295.0, 125.0, 31.0, 15.0),
        (300.0, 126.0, 31.5, None),
        (605.0, 127.0, 32.0, 16.0),
    ]

    got = memory_samples_5m(rows)

    assert [row["elapsed_s"] for row in got] == [0.0, 300.0, 605.0]
    assert got[0]["live_window_mb"] == 120.0
    assert got[0]["opra_reader_mb"] == 30.0
    assert got[0]["snapshot_publisher_mb"] == 15.0
    assert got[1]["snapshot_publisher_mb"] is None
    assert got[1]["total_mb"] == 157.5
    assert got[1]["processes_available"] == 2


def test_memory_growth_trend_identifies_acceleration_only_in_late_half():
    rows = []
    for i in range(13):
        elapsed = i * 300.0
        if i <= 6:
            value = 100.0 + i * 2.0
        else:
            value = 112.0 + (i - 6) * 12.0
        rows.append({
            "elapsed_s": elapsed,
            "live_window_mb": value,
            "opra_reader_mb": 30.0,
            "snapshot_publisher_mb": 10.0,
            "total_mb": value + 40.0,
        })

    trend = memory_growth_trend(rows, duration_s=3600.0)

    assert trend["late_growth_accelerating"] is True
    assert trend["second_half_mb_per_hour"]["live_window_mb"] > trend["first_half_mb_per_hour"]["live_window_mb"]


def test_memory_growth_trend_does_not_flag_flat_or_linear_memory():
    rows = []
    for i in range(13):
        elapsed = i * 300.0
        value = 100.0 + i * 2.0
        rows.append({
            "elapsed_s": elapsed,
            "live_window_mb": value,
            "opra_reader_mb": 30.0,
            "snapshot_publisher_mb": 10.0,
            "total_mb": value + 40.0,
        })

    trend = memory_growth_trend(rows, duration_s=3600.0)

    assert trend["late_growth_accelerating"] is False
