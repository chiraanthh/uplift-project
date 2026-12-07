"""Row-level validation of uploaded customers (CSV or JSON), before anything is scored.

Every row is checked on its own, so one bad row never blocks the rest:
    errors   -> the row is NOT scored (missing value, wrong type, unseen category, impossible value, duplicate id)
    warnings -> file-level notes (extra columns ignored, "Suburban" read as "Surburban", rows outside the
                training range). Out-of-range rows ARE scored; each carries out_of_range flags.
Row numbers are 1-based data rows (the header is not counted).
"""
from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass, field

from src.explain import PERSONA_FEATURES

ID_COLUMN = "id"
TEMPLATE_COLUMNS = [ID_COLUMN] + PERSONA_FEATURES
BINARY = ("mens", "womens", "newbie")
CATEGORICAL = ("zip_code", "channel")
# The Hillstrom file spells this level "Surburban"; people will type "Suburban".
ALIASES = {"zip_code": {"Suburban": "Surburban"}}
MAX_ERRORS_LISTED = 1000
COMBO_FLAG = "mens+womens"           # mens = womens = 0 never occurs in the training data


class FileError(ValueError):
    """The upload cannot be read at all (encoding, empty, no header, duplicate column names)."""


@dataclass
class Spec:
    """What a valid row looks like: categories from the fitted encoder, ranges from the training rows."""
    categories: dict[str, list[str]]
    train_min: dict[str, float]
    train_max: dict[str, float]
    seen_mens_womens: set[tuple[int, int]]


@dataclass
class Report:
    n_input: int = 0
    valid: list[dict] = field(default_factory=list)              # cleaned rows, each with id + row
    errors: list[dict] = field(default_factory=list)             # {row, id, column, code, message, value}
    bad_rows: list[dict] = field(default_factory=list)           # {row, id, values, errors[]}
    warnings: list[dict] = field(default_factory=list)           # {code, message, column, count}
    missing_columns: list[str] = field(default_factory=list)
    extra_columns: list[str] = field(default_factory=list)
    n_errors_total: int = 0


def _text(v) -> str:
    return "" if v is None else str(v).strip()


def _number(v) -> float | None:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(_text(v).replace(",", ""))
    except ValueError:
        return None


def _check_value(col: str, raw, spec: Spec) -> tuple[object, str | None, str | None]:
    """(clean value, error code, message). Code None = OK."""
    if raw is None or _text(raw) == "":
        return None, "missing_value", f"{col} is empty"
    if col in CATEGORICAL:
        s = _text(raw)
        s = ALIASES.get(col, {}).get(s, s)
        allowed = spec.categories[col]
        if s not in allowed:
            shown = ", ".join("Suburban" if a == "Surburban" else a for a in allowed)
            return None, "unseen_category", f"{col} '{_text(raw)}' is not one of: {shown}"
        return s, None, None
    x = _number(raw)
    if x is None or not math.isfinite(x):
        return None, "wrong_type", f"{col} must be a number, got '{_text(raw)}'"
    if col in BINARY:
        if x not in (0.0, 1.0):
            return None, "out_of_bounds", f"{col} must be 0 or 1, got '{_text(raw)}'"
        return int(x), None, None
    if col == "recency":
        if x != int(x):
            return None, "wrong_type", f"recency must be a whole number of months, got '{_text(raw)}'"
        if x < 0:
            return None, "out_of_bounds", f"recency cannot be negative, got '{_text(raw)}'"
        return int(x), None, None
    if col == "history" and x < 0:
        return None, "out_of_bounds", f"history (past-year spend) cannot be negative, got '{_text(raw)}'"
    return x, None, None


def out_of_range(row: dict, spec: Spec) -> list[str]:
    """Features outside the training min/max (tiny tolerance for float32 storage), plus the unseen
    mens/womens combination."""
    flags = [c for c in spec.train_min
             if row[c] < spec.train_min[c] - 1e-3 or row[c] > spec.train_max[c] + 1e-3]
    if (row["mens"], row["womens"]) not in spec.seen_mens_womens:
        flags.append(COMBO_FLAG)
    return flags


def validate_records(records: list[dict], columns: list[str], spec: Spec) -> Report:
    """Validate rows given as dicts. `columns` = the columns the caller supplied (CSV header or JSON keys)."""
    rep = Report(n_input=len(records))
    present = set(columns)
    rep.missing_columns = [c for c in PERSONA_FEATURES if c not in present]
    rep.extra_columns = [c for c in columns if c not in TEMPLATE_COLUMNS]
    if rep.extra_columns:
        rep.warnings.append({"code": "extra_columns", "column": None, "count": len(rep.extra_columns),
                             "message": "Ignored columns not used by the model: " + ", ".join(rep.extra_columns)
                                        + (" (history_segment is derived from history)"
                                           if "history_segment" in rep.extra_columns else "")})
    if rep.missing_columns:
        return rep                                    # file-level problem: no row can be scored
    seen_ids: set[str] = set()
    aliased = 0
    for i, rec in enumerate(records, start=1):
        rid = _text(rec.get(ID_COLUMN)) or str(i)
        errs, clean = [], {"row": i, "id": rid}
        if rid in seen_ids:
            errs.append({"column": ID_COLUMN, "code": "duplicate_id", "value": rid,
                         "message": f"id '{rid}' appears more than once"})
        seen_ids.add(rid)
        for col in PERSONA_FEATURES:
            val, code, msg = _check_value(col, rec.get(col), spec)
            if code:
                errs.append({"column": col, "code": code, "value": _text(rec.get(col)), "message": msg})
            else:
                clean[col] = val
                aliased += col in ALIASES and _text(rec.get(col)) in ALIASES[col]
        if errs:
            rep.n_errors_total += len(errs)
            room = MAX_ERRORS_LISTED - len(rep.errors)
            rep.errors += [{"row": i, "id": rid, **e} for e in errs[:max(room, 0)]]
            rep.bad_rows.append({"row": i, "id": rid,
                                 "values": {c: _text(rec.get(c)) for c in TEMPLATE_COLUMNS},
                                 "errors": [e["message"] for e in errs]})
        else:
            clean["out_of_range"] = out_of_range(clean, spec)
            rep.valid.append(clean)
    if aliased:
        rep.warnings.append({"code": "alias", "column": "zip_code", "count": aliased,
                             "message": f"{aliased} {'row' if aliased == 1 else 'rows'}: zip_code 'Suburban' read as the dataset's spelling "
                                        "'Surburban'"})
    oor = sum(bool(r["out_of_range"]) for r in rep.valid)
    if oor:
        rep.warnings.append({"code": "out_of_range", "column": None, "count": oor,
                             "message": f"{oor} {'row is' if oor == 1 else 'rows are'} outside the training data "
                                        "(scored, but less reliable)"})
    return rep


def parse_csv(data: bytes) -> tuple[list[dict], list[str], list[dict]]:
    """(records, header, row errors for rows with the wrong number of fields). Raises FileError."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise FileError("The file is not UTF-8 text. Save it as 'CSV UTF-8' and upload again.") from None
    if not text.strip():
        raise FileError("The file is empty.")
    reader = csv.reader(io.StringIO(text))
    try:
        header = [h.strip() for h in next(reader)]
    except (StopIteration, csv.Error) as e:
        raise FileError(f"Could not read the header row: {e}") from None
    dupes = sorted({h for h in header if header.count(h) > 1 and h})
    if dupes:
        raise FileError("Duplicate column names: " + ", ".join(dupes))
    records, shape_errors = [], []
    try:
        for fields in reader:
            if not any(f.strip() for f in fields):
                continue                                           # blank line
            if len(fields) != len(header):
                shape_errors.append({"index": len(records), "fields": len(fields)})
            records.append(dict(zip(header, fields)))
    except csv.Error as e:
        raise FileError(f"Could not parse the CSV after data row {len(records)}: {e}") from None
    return records, header, shape_errors


def add_shape_errors(rep: Report, records: list[dict], shape_errors: list[dict], n_header: int) -> Report:
    """Rows whose field count differs from the header are invalid even if the needed fields parsed."""
    bad = {e["index"] + 1: e["fields"] for e in shape_errors}
    if not bad:
        return rep
    keep = []
    for r in rep.valid:
        if r["row"] in bad:
            msg = f"has {bad[r['row']]} fields, the header has {n_header}"
            rep.n_errors_total += 1
            if len(rep.errors) < MAX_ERRORS_LISTED:
                rep.errors.append({"row": r["row"], "id": r["id"], "column": None, "code": "wrong_field_count",
                                   "value": "", "message": msg})
            rep.bad_rows.append({"row": r["row"], "id": r["id"],
                                 "values": {c: _text(records[r["row"] - 1].get(c)) for c in TEMPLATE_COLUMNS},
                                 "errors": [msg]})
        else:
            keep.append(r)
    rep.valid = keep
    rep.bad_rows.sort(key=lambda b: b["row"])
    return rep
