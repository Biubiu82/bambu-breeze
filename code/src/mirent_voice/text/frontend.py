"""Text frontend versions (docs/FRONTEND-V2.md).

The frontend = text -> words -> (phone, tone, stress, lang) ids. A model learns the ids of ONE frontend, so the
version travels with the data and the model:

    cache item        item["frontend_version"]            (missing = v1: every cache built before the field existed)
    Mirent 3 weights  V3Config.frontend_version in "cfg"  (missing = v1: every checkpoint saved before the field)
    inference         v3.data.text_batch(..., frontend=model.c.frontend_version)

    v1  the original frontend, frozen bit-for-bit (tests/data/frontend_v1_golden.json). Every existing cache and
        checkpoint (Mirent 1, 2, and Mirent 3 stage 1 / stage 2) uses it and must keep using it.
    v2  sentence-level language decision for Vietnamese utterances (language.analyze): diacritic-less words that
        are valid Vietnamese syllables are read as Vietnamese, and the normalizer's <en>...</en> acronym markup is
        no longer spoken as two words "en". Same symbol table (symbols_v1.json) and id spaces as v1.

Rules: a version, once released, never changes its output (a new behaviour = a new version string); new training
runs use FRONTEND_LATEST; data and model of different versions are never mixed (FrontendMismatchError).
"""
from __future__ import annotations

FRONTEND_V1 = "v1"
FRONTEND_V2 = "v2"
FRONTEND_V3 = "v3"      # v2 for vi/en byte for byte + zh/ja (text/cjk.py), table symbols_v3.json (= v1 + appended)
FRONTEND_VERSIONS = (FRONTEND_V1, FRONTEND_V2, FRONTEND_V3)
# (data, model) pairs that read the same ids: v3 is a strict superset of v2 (same vi/en output, same first 93 symbols)
COMPATIBLE = {(FRONTEND_V2, FRONTEND_V3)}
FRONTEND_LEGACY = FRONTEND_V1      # what an item / checkpoint without the field was built with
FRONTEND_LATEST = FRONTEND_V2      # default of NEW caches (v2.prep) and NEW training runs (v3.train_v3)


class FrontendMismatchError(ValueError):
    """Data and model (or two data sources) built with different text frontends."""


def check_frontend(version: str) -> str:
    if version not in FRONTEND_VERSIONS:
        raise ValueError(f"unknown text frontend {version!r} (known: {', '.join(FRONTEND_VERSIONS)})")
    return version


def frontend_of(item: dict) -> str:
    """Frontend version of a cache item (prep pass 1); items written before the field existed are v1."""
    return item.get("frontend_version", FRONTEND_LEGACY)


def check_match(data_version: str, model_version: str, what: str = "cache") -> None:
    if data_version != model_version and (data_version, model_version) not in COMPATIBLE:
        raise FrontendMismatchError(
            f"text frontend mismatch: {what} is {data_version}, model is {model_version}. A model must read the ids "
            f"of the frontend it was trained with (docs/FRONTEND-V2.md): rebuild the {what} with "
            f"`v2.prep --frontend {model_version}` or train with `--frontend {data_version}`.")
