"""Settings selected on Kubric in the paper, one per checkpoint and input size.

Block, timestep t and confidence exponent beta were selected by position
accuracy on 20 Kubric MOVi-E validation clips (movi_e_val_00000 to
movi_e_val_00019, 5,120 queries); the visibility rule and thresholds were then
selected by average Jaccard on the same clips. Nothing was tuned on DAVIS,
Kinetics or RGB-Stacking.
"""
from __future__ import annotations

from .tracker import Settings

SETTINGS = {
    # Main results (Tables 1 and 2)
    "cogvideox_2b": Settings("cogvideox_2b", (480, 720), block=17, t=19, beta=2.0,
                             visibility="combo", threshold=(0.16, 1.0)),
    "wan21_1_3b": Settings("wan21_1_3b", (480, 832), block=18, t=129, beta=2.0,
                           visibility="cycle", threshold=1.5),
    "cosmos_predict2_2b": Settings("cosmos_predict2_2b", (480, 720), block=26, t=308, beta=1.0,
                                   visibility="combo", threshold=(0.08, 1.75)),
    "cosmos_predict2_2b_704x1280": Settings("cosmos_predict2_2b", (704, 1280), block=26, t=308, beta=1.0,
                                            visibility="combo", threshold=(0.06, 1.75)),
    # Checkpoint-size study (Table 5)
    "cogvideox_5b": Settings("cogvideox_5b", (480, 720), block=16, t=4, beta=1.0,
                             visibility="combo", threshold=(0.10, 1.25)),
    "wan21_14b": Settings("wan21_14b", (480, 832), block=17, t=129, beta=4.0,
                          visibility="combo", threshold=(0.12, 1.25)),
    "cosmos_predict2_14b": Settings("cosmos_predict2_14b", (480, 720), block=31, t=308, beta=2.0,
                                    visibility="combo", threshold=(0.07, 1.25)),
}

# Scores reported in the paper (AJ, delta_avg, OA), TAP-Vid first-mode queries.
PAPER_RESULTS = {
    ("cogvideox_2b", "davis"): (45.21, 61.27, 76.14),
    ("cogvideox_2b", "kinetics"): (44.00, 59.53, 79.08),
    ("cogvideox_2b", "rgb_stacking"): (54.21, 73.49, 77.70),
    ("wan21_1_3b", "davis"): (43.64, 57.42, 79.22),
    ("wan21_1_3b", "kinetics"): (38.98, 53.10, 79.55),
    ("cosmos_predict2_2b", "davis"): (39.73, 54.83, 74.64),
    ("cosmos_predict2_2b", "kinetics"): (39.63, 54.70, 77.58),
    ("cosmos_predict2_2b_704x1280", "davis"): (39.93, 56.37, 70.52),
    ("cogvideox_5b", "davis"): (39.06, 54.65, 73.50),
    ("wan21_14b", "davis"): (42.33, 58.07, 77.33),
    ("cosmos_predict2_14b", "davis"): (41.67, 56.31, 78.99),
}
