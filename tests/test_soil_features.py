from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from landlab_data_prep.soil_features import classify_soil_texture


# One mixture well inside each class of the USDA texture triangle: sand, silt, clay in percent.
@pytest.mark.parametrize(
    ("name", "sand", "silt", "clay", "expected"),
    [
        ("sand", 92, 5, 3, 1),
        ("loamy sand", 82, 12, 6, 2),
        ("sandy loam", 65, 25, 10, 3),
        ("loam", 40, 40, 20, 4),
        ("silt loam", 20, 65, 15, 5),
        ("silt", 7, 87, 6, 6),
        ("sandy clay loam", 60, 13, 27, 7),
        ("clay loam", 33, 33, 34, 8),
        ("silty clay loam", 10, 56, 34, 9),
        ("sandy clay", 52, 6, 42, 10),
        ("silty clay", 7, 46, 47, 11),
        ("clay", 20, 20, 60, 12),
    ],
)
def test_each_usda_texture_class(name: str, sand: int, silt: int, clay: int, expected: int) -> None:
    assert sand + silt + clay == 100
    assert classify_soil_texture(sand, silt, clay) == expected, name


def test_clay_with_much_sand_is_not_silty_clay() -> None:
    assert classify_soil_texture(42, 13, 45) == 12


def test_every_whole_percent_mixture_has_a_class() -> None:
    unclassified = [
        (sand, 100 - sand - clay, clay)
        for sand in range(101)
        for clay in range(101 - sand)
        if classify_soil_texture(sand, 100 - sand - clay, clay) == 0
    ]
    assert unclassified == []
