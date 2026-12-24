from quant_lab import option_combos as oc


def leg(right, strike, size, t="13:15:42.1", multi=False):
    return {"symbol": f"SPX270319{right}{strike * 1000:08d}", "size": size, "time": f"2026-12-23T{t}-05:00", "multi": multi}


BOX = [("C", 7000), ("C", 8000), ("P", 7000), ("P", 8000)]


def test_box_is_marked_even_when_legs_print_in_pieces():
    t = [leg(*k, 200) for k in BOX] + [leg(*k, 4800, "13:15:42.9") for k in BOX] + [leg("C", 7400, 2299)]
    assert oc.mark_boxes(t) == 8 and [x["multi"] for x in t] == [True] * 8 + [False]


def test_unequal_missing_or_distant_legs_are_not_a_box():
    assert oc.mark_boxes([leg(*k, 500) for k in BOX[:3]]) == 0
    assert oc.mark_boxes([leg(*k, 500 + i) for i, k in enumerate(BOX)]) == 0
    assert oc.mark_boxes([leg(*k, n) for k, n in zip(BOX, (700, 500, 500, 700), strict=True)]) == 4   # 2026-12-23 15:26:34 实例
    assert oc.mark_boxes([leg(*k, n) for k, n in zip(BOX, (700, 100, 100, 700), strict=True)]) == 0
    assert oc.mark_boxes([leg(*k, 500, f"13:15:4{i * 3}.0") for i, k in enumerate(BOX)]) == 0
