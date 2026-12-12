"""Feature list shared by the video-level failure detector."""

FEATURES = [
    "n_objects",
    "p_mean",
    "p_min",
    "p_q10",
    "p_q25",
    "p_q50",
    "p_q75",
    "frac_p_lt_005",
    "frac_p_lt_010",
    "frac_p_lt_020",
    "frac_p_lt_035",
    "frac_p_lt_050",
    "empty_rate",
    "tiny_rate",
    "small_rate",
    "area_mean",
    "obj_score_mean",
    "iou_head_mean",
    "pos16_mean",
    "neg_max_mean",
    "neg_high_rate",
    "empty_or_dark",
]


SIMPLE_FEATURES = [
    "n_objects",
    "p_mean",
    "p_min",
    "frac_p_lt_010",
    "empty_rate",
    "tiny_rate",
    "obj_score_mean",
    "neg_max_mean",
]
