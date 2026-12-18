#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DeSlopBench Official Frozen Evaluator (`ReaderSim` + `FactualAnchorGate`)
"""
from evaluators.readersim_v21_official import (  # noqa: F401
    DEFAULT_HF_QWEN_REPO_ID,
    DEFAULT_WEIGHTS_PATH,
    OFFICIAL_WEIGHTS_SHA256,
    SENSOR_NAMES_14D,
    GenreAgnosticCognitiveReaderSimV2,
    OfficialCSlopBenchEvaluator,
    OfficialDeSlopBenchEvaluator,
    compute_bipolar_calibrated_score,
    compute_doc_14d_sensors,
    evaluate_factual_anchors,
    main,
    raw_to_readability_100,
    split_into_viewport_chunks,
    unify_eval_raw_v2,
)

if __name__ == "__main__":
    main()
