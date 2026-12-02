import re, unicodedata
FP_TEAM = {"JAC": "JAX", "LAR": "LA", "WSH": "WAS", "LVR": "LV", "KCC": "KC", "GBP": "GB", "NOS": "NO", "TBB": "TB",
           "SFO": "SF", "NEP": "NE"}

def norm(n):
    n = unicodedata.normalize("NFKD", str(n)).encode("ascii", "ignore").decode().lower()
    n = re.sub(r"[.'`,-]", "", n)
    n = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", n)
    return re.sub(r"\s+", " ", n).strip()
