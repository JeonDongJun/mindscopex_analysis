"""Run the cached-boundary control on one bounded Colab L4."""

import os

import run_qwen9b_tsp_thinking_colab_20261122 as controller

if __name__ == "__main__":
    os.environ["TSP50_COLAB_CLI_08"] = "1"
    controller.SESSION = "tsp50-workrate-cached-20261122"
    controller.REMOTE = "/content/" + controller.SESSION
    controller.DEFAULT_OUT = controller.ROOT / "results/qwen9b_tsp_workrate_anchor_20261122/cached"
    controller.BUNDLE = controller.ROOT / "_workspace/qwen9b_tsp_workrate_cached_anchor_20261122"
    controller.WORKER = "experiments/jobs/qwen9b_tsp_workrate_cached_anchor_20261122.py"
    controller.FILES = (
        controller.WORKER,
        "experiments/jobs/qwen9b_tsp_workrate_anchor_20261122.py",
        "experiments/jobs/qwen9b_tsp_answer_only_20261122.py",
        "experiments/jobs/qwen9b_answer_only_grammar.py",
        "experiments/assets/qwen9b_tsp_workrate_anchor_20261122/joint_L19.npy",
        controller.COHORT,
        "experiments/jobs/qwen9b_tsp_thinking_20261122.py",
        "experiments/jobs/cognitive_traps_budget_close_20261103.py",
        "experiments/jobs/ct_or_clear_v03_qwen_native_20261115.py",
    )
    raise SystemExit(controller.main())
