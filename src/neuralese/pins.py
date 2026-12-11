"""Pinned inputs: every download is fixed to an exact revision and checksum."""

CORPUS_URL = (
    "https://raw.githubusercontent.com/futurulus/coop-nets/"
    "667923562bc263f71b81fadb94b1224eef7da3b8/behavioralAnalysis/humanOutput/filteredCorpus.csv"
)
CORPUS_SHA256 = "5bd3567703b9b8e954112710a53688bd4020dc3413b2149fb067bd8f6b87a508"

TWOHOP_URL = (
    "https://huggingface.co/datasets/soheeyang/TwoHopFact/resolve/"
    "59a84cd883f71641a03fb6fa50da92a9603e7845/TwoHopFact.csv"
)
TWOHOP_SHA256 = "522d3764eba5c297f9fc630073ce5e897eac134e1d04824fed4d5349e605e338"

# name -> (model id, revision)
MODELS: dict[str, tuple[str, str]] = {
    "qwen": ("Qwen/Qwen2.5-1.5B", "8faed761d45a263340a0528343f099c05c9a4323"),
    "pythia": ("EleutherAI/pythia-410m", "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"),
}

# Stage 0's choice (docs/measurements/2026-12-stage0-gpu.md): the model the thoughts half translates,
# its number format, and the small model used for quick development runs.
THOUGHTS_MODEL = "qwen"
THOUGHTS_FORMAT = "float32"
DEV_MODEL = "pythia"
# The two largest categories of the training and development survivors, named before the test
# questions were read. Stage 3's headline must pass with and without them (owner ruling 2026-12-11).
CONCENTRATED_CATEGORIES = ("person-birthcity-cntry", "univ-hqcity-cntry")
