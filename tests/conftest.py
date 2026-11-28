import pytest


@pytest.fixture
def model_dir(tmp_path):
    d = tmp_path / "weights"
    d.mkdir()
    return d
