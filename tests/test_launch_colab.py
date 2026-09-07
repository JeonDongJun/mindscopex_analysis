from experiments.runners.launch_colab import JOB_PATHS, requested_hardware, session_hardware


def test_session_hardware_parses_colab_status() -> None:
    output = "[mindscopex] gpu-host.example | Hardware: H100 | Variant: GPU | Status: IDLE\n"

    assert session_hardware(output) == "H100"


def test_session_hardware_returns_none_for_missing_session() -> None:
    assert session_hardware("[colab] Session 'mindscopex' not found.\n") is None


def test_requested_hardware_prefers_gpu_then_tpu_then_cpu() -> None:
    assert requested_hardware("a100", None) == "A100"
    assert requested_hardware(None, "v6e1") == "V6E1"
    assert requested_hardware(None, None) == "CPU"


def test_choice_margin_job_is_remote_launchable() -> None:
    assert JOB_PATHS["crt_choice_margins"] == "experiments/jobs/crt_choice_margins.py"


def test_choice_layer_patching_job_is_remote_launchable() -> None:
    assert JOB_PATHS["choice_layer_patching"] == "experiments/jobs/choice_layer_patching.py"


def test_residual_direction_transfer_job_is_remote_launchable() -> None:
    assert (
        JOB_PATHS["residual_direction_transfer"]
        == "experiments/jobs/residual_direction_transfer.py"
    )


def test_residual_direction_token_controls_job_is_remote_launchable() -> None:
    assert JOB_PATHS["residual_direction_token_controls"] == (
        "experiments/jobs/residual_direction_token_controls.py"
    )
