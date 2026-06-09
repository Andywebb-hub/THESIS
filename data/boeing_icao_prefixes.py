# data/boeing_icao_prefixes.py
# Known ICAO24 prefixes for Boeing aircraft (first 3 hex digits)
BOEING_PREFIXES = {
    "A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9",
    "AA", "AB", "AC", "AD", "AE", "AF", "B0", "B1", "B2", "B3",
    "B4", "B5", "B6", "B7", "B8", "B9", "BA", "BB", "BC", "BD",
    "BE", "BF", "C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7",
    "C8", "C9", "CA", "CB", "CC", "CD", "CE", "CF"
}

def is_boeing_by_icao24(icao24):
    """Return True if ICAO24 starts with a Boeing prefix."""
    return icao24[:2].upper() in BOEING_PREFIXES