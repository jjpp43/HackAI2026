"""
utils.py
--------
Shared utility functions used across multiple modules (app.py, scoring.py, etc.).

Kept in a separate module to avoid circular imports — scoring.py needs
is_infrastructure() but cannot import from app.py.
"""

import pandas as pd

# Buildings that are utility/infrastructure rather than occupiable campus buildings.
# These are excluded from the ranked investment shortlist and from min-max normalization
# in scoring.py so they don't distort the scoring scale for campus buildings.
_INFRASTRUCTURE_KEYWORDS = [
    "substation", "electric sub", "elec sub",
    "power plant", "powerplant",
    "chiller", "chilled water",
    "boiler plant", "boilerplant",
    "pump station", "pumping station",
    "utility plant", "utility vault", "utility building",
    "steam plant",
    "transformer",
    "generator building",
    "mechanical plant",
    "central plant",
    "electrical vault",
    "energy center",
]


def is_infrastructure(row: pd.Series) -> bool:
    """
    Return True if this building is utility/infrastructure (not a capital-investment candidate).
    Checks both buildingname and sitename against the infrastructure keyword list.
    Case-insensitive substring match — intentionally broad to catch variants.
    """
    name_fields = [
        str(row.get("buildingname") or "").lower(),
        str(row.get("sitename") or "").lower(),
    ]
    for name in name_fields:
        for kw in _INFRASTRUCTURE_KEYWORDS:
            if kw in name:
                return True
    return False
