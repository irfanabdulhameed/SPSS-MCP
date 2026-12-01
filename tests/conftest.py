import shutil
from pathlib import Path

import pytest

from spss_mcp.config import Settings

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    data = tmp_path / "data"
    data.mkdir()
    for f in FIXTURES.glob("*.sav"):
        shutil.copy(f, data / f.name)
    out = data / "output"
    out.mkdir()
    return Settings(data_dirs=(data.resolve(),), output_dir=out.resolve())
