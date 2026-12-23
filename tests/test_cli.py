import pytest

from rag_v1.cli import main


def test_requires_a_command():
    with pytest.raises(SystemExit):
        main([])
