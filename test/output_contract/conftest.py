import pytest
from pathlib import Path
from ncct_utils.rncct_config import rNCCTConfig
from ncct_utils.rncct_process import run_config

INPUT = str(Path(__file__).parent.parent / "data" / "SIM" / "C_resampled_symmetric.nii.gz")


@pytest.fixture(scope="session")
def pipeline_output(tmp_path_factory) -> Path:
    output = tmp_path_factory.mktemp("OP")
    cfg = rNCCTConfig(
        input=INPUT,
        output=str(output),
        caching=True,
        debug=True,
        thin2thick=True
    )
    run_config(cfg)

    return output
