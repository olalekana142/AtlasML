"""Audit the ingested table: turn what we know about the data into explicit findings.

Where this sits
---------------
    fraud_train.parquet ─► audit_dataset() ─► artifacts/data_audit.json
                                                    │
                                                    └─► informs the data contract and feature review

Profile versus audit
--------------------
* `data_profile.json` (scripts/profile_dataset.py) describes what the data looks like.
* `data_audit.json` (this script) judges the data against explicit checks and
  thresholds, and ends with a list of columns a person should review before
  they are used as features.

What the audit answers
----------------------
1. Integrity: are IDs unique, labels binary, amounts and times sane? (exact counts)
2. Does a column's missingness depend on the fraud label?
3. Which columns are missing together, and which of those patterns are near-identical?
4. Which columns are constant or near-constant?
5. What do the categorical columns contain?
6. Is the `_has_identity` flag present and consistent with the identity fields?
7. Which columns need a manual feature review, and why?

Design principles
-----------------
* **No leakage from the future.** Anything that uses the fraud label is computed
  on the earliest part of the data only (`label_stats_time_fraction`). The audit
  guides feature decisions, so if it looked at labels from the period we later
  hold out for testing, the test results would be flattered. Integrity checks
  use every row, because they do not involve the label.

* **Exact, not approximate.** The profile uses approximate distinct counts. Here
  every number is exact, because a check like "TransactionID is unique" is
  either true or it is not.

* **Reproducible.** The same Parquet file and the same configuration always give
  a byte-identical report. The report therefore records a SHA-256 hash of the
  input and the full configuration, contains no timestamps, and breaks every
  tie in a fixed order.

* **Thresholds are configuration, not code.** Every cut-off lives in
  `DEFAULT_CONFIG`, can be overridden with `--config`, and is copied into the
  report, so a finding can always be traced to the rule that produced it.

* **Usable as a gate.** The script exits with code 1 if any check fails, so a
  pipeline or CI job can stop on bad data.

Usage
-----
    python scripts/audit_dataset.py
    python scripts/audit_dataset.py --input data/processed/fraud_train.parquet \
        --output artifacts/data_audit.json --config my_audit_config.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import duckdb

AUDIT_VERSION = "1.1"

DEFAULT_CONFIG: dict = {
    "id_column": "TransactionID",
    "target_column": "isFraud",
    "time_column": "TransactionDT",
    "amount_column": "TransactionAmt",
    "identity_flag_column": "_has_identity",
    # Columns that come from train_identity.csv.
    "identity_column_prefixes": ["id_"],
    "identity_extra_columns": ["DeviceType", "DeviceInfo"],
    # Label-based statistics use only rows up to this quantile of the time column.
    "label_stats_time_fraction": 0.8,
    # Flag a column when its missing rate differs between fraud and legitimate
    # rows by at least this much (absolute difference of rates, 0-1).
    "label_missingness_gap_threshold": 0.05,
    # Columns at or above this missing rate are "highly incomplete".
    "high_missing_threshold": 0.5,
    # Columns at or above this missing rate go on the manual review list.
    "review_missing_threshold": 0.9,
    # A column is near-constant when one value covers this share of non-null rows.
    "near_constant_threshold": 0.99,
    # Report pairs of missingness patterns with at least this Jaccard similarity.
    "pattern_similarity_threshold": 0.9,
    "categorical_top_n": 10,
    "high_cardinality_threshold": 50,
}

NUMERIC_PREFIXES = (
    "TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT",
    "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT",
    "FLOAT", "DOUBLE", "DECIMAL", "REAL",
)
CATEGORICAL_PREFIXES = ("VARCHAR", "BOOLEAN")


def quote(name: str) -> str:
    """Quote a column name for SQL, so names with odd characters are safe."""
    return '"' + name.replace('"', '""') + '"'


def rate(part: int, whole: int) -> float:
    """A share between 0 and 1, rounded so reports compare cleanly between runs."""
    return round(part / whole, 6) if whole else 0.0


def sha256_of(path: Path) -> str:
    """Fingerprint the input file, so a report can be tied to the exact data it describes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_check(name: str, passed: bool, observed, expected: str) -> dict:
    """Record one pass/fail check together with what was seen and what was expected."""
    return {
        "check": name,
        "status": "pass" if passed else "fail",
        "observed": observed,
        "expected": expected,
    }


# --------------------------------------------------------------------------- #
# 1. Integrity
# --------------------------------------------------------------------------- #
def audit_integrity(con, cfg: dict, names: list[str], row_count: int) -> dict:
    """Check the properties every later stage silently assumes.

    Ingestion checked the raw CSVs. This checks the joined table that models
    will actually read, and it counts exactly: a join can introduce duplicates
    that neither source file had on its own.
    """
    required = [
        cfg["id_column"], cfg["target_column"], cfg["time_column"], cfg["amount_column"],
    ]
    missing_required = [c for c in required if c not in names]
    checks = [
        make_check("required_columns_present", not missing_required, missing_required, "[]"),
        make_check("dataset_not_empty", row_count > 0, row_count, "> 0"),
    ]
    if missing_required or row_count == 0:
        return {"checks": checks, "time_range": None}

    id_c, tgt, time_c, amt = (quote(c) for c in required)
    (distinct_ids, null_ids, null_tgt, bad_tgt, null_amt, bad_amt,
     null_time, bad_time, t_min, t_max) = con.execute(
        f"""
        SELECT
            COUNT(DISTINCT {id_c}),
            COUNT(*) - COUNT({id_c}),
            COUNT(*) - COUNT({tgt}),
            COUNT(*) FILTER (WHERE {tgt} IS NOT NULL AND {tgt} NOT IN (0, 1)),
            COUNT(*) - COUNT({amt}),
            COUNT(*) FILTER (WHERE {amt} <= 0),
            COUNT(*) - COUNT({time_c}),
            COUNT(*) FILTER (WHERE {time_c} < 0),
            MIN({time_c}),
            MAX({time_c})
        FROM data
        """
    ).fetchone()

    checks += [
        make_check("transaction_id_unique", distinct_ids == row_count,
                   {"distinct_ids": distinct_ids, "rows": row_count,
                    "duplicate_rows": row_count - distinct_ids - null_ids},
                   "distinct_ids == rows"),
        make_check("transaction_id_not_null", null_ids == 0, null_ids, "0"),
        make_check("target_not_null", null_tgt == 0, null_tgt, "0"),
        make_check("target_is_binary", bad_tgt == 0, bad_tgt, "0 values outside {0, 1}"),
        make_check("amount_not_null", null_amt == 0, null_amt, "0"),
        make_check("amount_positive", bad_amt == 0, bad_amt, "0 values <= 0"),
        make_check("time_not_null", null_time == 0, null_time, "0"),
        make_check("time_non_negative", bad_time == 0, bad_time, "0 values < 0"),
    ]
    time_range = {
        "min": t_min,
        "max": t_max,
        # TransactionDT is a time delta in seconds from an undisclosed reference point.
        "span_days_if_seconds": round((t_max - t_min) / 86400, 2),
    }
    return {"checks": checks, "time_range": time_range}


# --------------------------------------------------------------------------- #
# Shared: exact missing counts
# --------------------------------------------------------------------------- #
def missing_counts(con, names: list[str], row_count: int, where: str = "") -> dict[str, int]:
    """Count missing values for every column in a single scan of the file."""
    select = ", ".join(f"COUNT({quote(c)})" for c in names)
    non_null = con.execute(f"SELECT {select} FROM data {where}").fetchone()
    return {c: row_count - n for c, n in zip(names, non_null)}


# --------------------------------------------------------------------------- #
# 2. Missingness by fraud label (training period only)
# --------------------------------------------------------------------------- #
def audit_label_missingness(con, cfg: dict, names: list[str]) -> dict:
    """Compare how often each column is missing for fraud versus legitimate rows.

    In fraud data, *whether* a field is filled in is often a signal in itself.
    If a column is missing far more (or less) often for fraud, then filling the
    gaps with an average would erase that signal, and a "was missing" indicator
    is probably worth keeping as a feature.

    Only the earliest rows by time are used, so the labels of the later
    hold-out period never influence these numbers.
    """
    tgt, time_c = quote(cfg["target_column"]), quote(cfg["time_column"])
    fraction = cfg["label_stats_time_fraction"]
    cutoff = con.execute(
        f"SELECT quantile_disc({time_c}, {float(fraction)}) FROM data"
    ).fetchone()[0]

    features = [c for c in names if c != cfg["target_column"]]
    select = ", ".join(f"COUNT({quote(c)})" for c in features)
    rows = con.execute(
        f"""
        SELECT {tgt}, COUNT(*), {select}
        FROM data
        WHERE {time_c} <= {cutoff}
        GROUP BY {tgt}
        ORDER BY {tgt}
        """
    ).fetchall()
    by_label = {int(r[0]): r[1:] for r in rows}
    legit, fraud = by_label.get(0), by_label.get(1)
    if legit is None or fraud is None:
        return {"error": "Training period does not contain both classes."}

    n_legit, n_fraud = legit[0], fraud[0]
    threshold = cfg["label_missingness_gap_threshold"]
    columns = []
    for i, name in enumerate(features, start=1):
        miss_legit, miss_fraud = n_legit - legit[i], n_fraud - fraud[i]
        if miss_legit == 0 and miss_fraud == 0:
            continue
        rate_legit, rate_fraud = rate(miss_legit, n_legit), rate(miss_fraud, n_fraud)
        gap = round(rate_fraud - rate_legit, 6)
        columns.append({
            "name": name,
            "missing_rate_legit": rate_legit,
            "missing_rate_fraud": rate_fraud,
            "gap_fraud_minus_legit": gap,
            "flagged": abs(gap) >= threshold,
        })
    columns.sort(key=lambda c: (-abs(c["gap_fraud_minus_legit"]), c["name"]))

    return {
        "scope": {
            "description": "Earliest rows by time only, so the later hold-out "
                           "period does not influence feature decisions.",
            "time_fraction": fraction,
            "time_cutoff_inclusive": cutoff,
            "rows": n_legit + n_fraud,
            "legit_rows": n_legit,
            "fraud_rows": n_fraud,
            "fraud_rate": rate(n_fraud, n_legit + n_fraud),
        },
        "gap_threshold": threshold,
        "columns_with_missing_values": len(columns),
        "flagged_count": sum(c["flagged"] for c in columns),
        "columns": columns,
    }


# --------------------------------------------------------------------------- #
# 3. Missingness patterns of highly incomplete columns
# --------------------------------------------------------------------------- #
def audit_missing_patterns(con, cfg: dict, names: list[str], missing: dict[str, int],
                           row_count: int) -> tuple[dict, dict[str, int]]:
    """Group columns by null mask, then group near-identical masks into families.

    Returns the report section and a column -> family_id mapping.
    """
    incomplete = [c for c in names if missing[c] > 0]
    high_threshold = cfg["high_missing_threshold"]
    high = [c for c in incomplete if rate(missing[c], row_count) >= high_threshold]

    # Columns can only share a null mask if they have the same missing count,
    # so bucket by count first and then verify the masks row by row.
    buckets: dict[int, list[str]] = {}
    for c in incomplete:
        buckets.setdefault(missing[c], []).append(c)

    groups: list[list[str]] = []
    for count in sorted(buckets, reverse=True):
        remaining = buckets[count]
        while remaining:
            rep, rest = remaining[0], remaining[1:]
            if not rest:
                groups.append([rep])
                break
            select = ", ".join(
                f"COUNT(*) FILTER (WHERE ({quote(c)} IS NULL) <> ({quote(rep)} IS NULL))"
                for c in rest
            )
            mismatches = con.execute(f"SELECT {select} FROM data").fetchone()
            groups.append([rep] + [c for c, m in zip(rest, mismatches) if m == 0])
            remaining = [c for c, m in zip(rest, mismatches) if m != 0]

    groups.sort(key=lambda g: (-missing[g[0]], names.index(g[0])))
    # Union-find over patterns, so near-identical patterns end up in one family.
    parent = list(range(len(groups)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Similarity between different patterns: Jaccard index of the sets of rows
    # where each pattern is missing.
    reps = [g[0] for g in groups]
    pairs = [(i, j) for i in range(len(reps)) for j in range(i + 1, len(reps))]
    similar = []
    chunk = 500
    for start in range(0, len(pairs), chunk):
        part = pairs[start:start + chunk]
        select = ", ".join(
            f"COUNT(*) FILTER (WHERE {quote(reps[i])} IS NULL AND {quote(reps[j])} IS NULL)"
            for i, j in part
        )
        both_missing = con.execute(f"SELECT {select} FROM data").fetchone()
        for (i, j), inter in zip(part, both_missing):
            union = missing[reps[i]] + missing[reps[j]] - inter
            jaccard = rate(inter, union)
            if jaccard >= cfg["pattern_similarity_threshold"]:
                root_i, root_j = find(i), find(j)
                parent[max(root_i, root_j)] = min(root_i, root_j)
                similar.append({
                    "group_a": i + 1,
                    "group_b": j + 1,
                    "jaccard_similarity": jaccard,
                    "rows_missing_in_both": inter,
                })
    similar.sort(key=lambda p: (-p["jaccard_similarity"], p["group_a"], p["group_b"]))

    family_of_root: dict[int, int] = {}
    group_family = []
    for i in range(len(groups)):
        group_family.append(family_of_root.setdefault(find(i), len(family_of_root) + 1))

    group_records = [
        {
            "group_id": i + 1,
            "family_id": group_family[i],
            "missing_count": missing[g[0]],
            "missing_rate": rate(missing[g[0]], row_count),
            "highly_incomplete": rate(missing[g[0]], row_count) >= high_threshold,
            "column_count": len(g),
            "columns": g,
        }
        for i, g in enumerate(groups)
    ]
    families = []
    for family_id in range(1, len(family_of_root) + 1):
        members = [r for r in group_records if r["family_id"] == family_id]
        rates = [r["missing_rate"] for r in members]
        families.append({
            "family_id": family_id,
            "group_ids": [r["group_id"] for r in members],
            "column_count": sum(r["column_count"] for r in members),
            "missing_rate_min": min(rates),
            "missing_rate_max": max(rates),
        })
    column_family = {c: group_family[i] for i, g in enumerate(groups) for c in g}

    report = {
        "high_missing_threshold": high_threshold,
        "columns_with_missing_values": len(incomplete),
        "highly_incomplete_column_count": len(high),
        "pattern_count": len(groups),
        "highly_incomplete_pattern_count": sum(r["highly_incomplete"] for r in group_records),
        "similarity_threshold": cfg["pattern_similarity_threshold"],
        "family_count": len(families),
        "families": families,
        "groups": group_records,
        "similar_group_pairs": similar,
    }
    return report, column_family


# --------------------------------------------------------------------------- #
# 4. Constant and near-constant columns
# --------------------------------------------------------------------------- #
def value_stats(con, names: list[str]) -> dict[str, dict]:
    """Exact distinct count and most frequent value for every column.

    One query per column. Ties for the most frequent value are broken by the
    value itself, so the answer is the same on every run.
    """
    stats = {}
    for c in names:
        row = con.execute(
            f"""
            SELECT COUNT(*) OVER () AS distinct_count, CAST(v AS VARCHAR) AS top_value, n
            FROM (
                SELECT {quote(c)} AS v, COUNT(*) AS n
                FROM data WHERE {quote(c)} IS NOT NULL GROUP BY 1
            )
            ORDER BY n DESC, top_value ASC
            LIMIT 1
            """
        ).fetchone()
        stats[c] = (
            {"distinct_count": row[0], "top_value": row[1], "top_count": row[2]}
            if row else {"distinct_count": 0, "top_value": None, "top_count": 0}
        )
    return stats


def audit_constants(cfg: dict, names: list[str], stats: dict[str, dict],
                    missing: dict[str, int], row_count: int) -> dict:
    """Find columns that carry little or no information.

    A constant column cannot help a model. A near-constant one might (a rare
    value can be exactly the fraud signal), which is why these are flagged for
    review and not dropped automatically.
    """
    constant, near_constant = [], []
    for c in names:
        if c == cfg["target_column"]:
            continue
        s, non_null = stats[c], row_count - missing[c]
        record = {
            "name": c,
            "distinct_count": s["distinct_count"],
            "top_value": s["top_value"],
            "top_value_share_of_non_null": rate(s["top_count"], non_null),
            "missing_rate": rate(missing[c], row_count),
        }
        if s["distinct_count"] <= 1:
            constant.append(record)
        elif record["top_value_share_of_non_null"] >= cfg["near_constant_threshold"]:
            near_constant.append(record)
    near_constant.sort(key=lambda r: (-r["top_value_share_of_non_null"], r["name"]))
    return {
        "near_constant_threshold": cfg["near_constant_threshold"],
        "constant_count": len(constant),
        "near_constant_count": len(near_constant),
        "constant": constant,
        "near_constant": near_constant,
    }


# --------------------------------------------------------------------------- #
# 5. Categorical value summaries
# --------------------------------------------------------------------------- #
def audit_categoricals(con, cfg: dict, schema: list[tuple], stats: dict[str, dict],
                       missing: dict[str, int], row_count: int) -> dict:
    """Summarise each text and boolean column: how many values, and the most common ones.

    This is what the data contract's "allowed values" rules will be based on,
    and it shows which columns have too many categories to one-hot encode.
    Labels are not used here.
    """
    columns = []
    for name, dtype in schema:
        if not dtype.upper().startswith(CATEGORICAL_PREFIXES):
            continue
        top = con.execute(
            f"""
            SELECT CAST({quote(name)} AS VARCHAR) AS v, COUNT(*) AS n
            FROM data WHERE {quote(name)} IS NOT NULL
            GROUP BY 1 ORDER BY n DESC, v ASC
            LIMIT {int(cfg["categorical_top_n"])}
            """
        ).fetchall()
        columns.append({
            "name": name,
            "data_type": dtype,
            "distinct_count": stats[name]["distinct_count"],
            "missing_rate": rate(missing[name], row_count),
            "high_cardinality": stats[name]["distinct_count"] > cfg["high_cardinality_threshold"],
            "top_values": [
                {"value": v, "count": n, "share_of_rows": rate(n, row_count)} for v, n in top
            ],
        })
    return {"top_n": cfg["categorical_top_n"], "column_count": len(columns), "columns": columns}


# --------------------------------------------------------------------------- #
# 6. Identity flag
# --------------------------------------------------------------------------- #
def identity_columns(cfg: dict, names: list[str]) -> list[str]:
    """Return the columns that came from the identity file."""
    prefixes = tuple(cfg["identity_column_prefixes"])
    extra = set(cfg["identity_extra_columns"])
    return [c for c in names if c.startswith(prefixes) or c in extra]


def audit_identity_flag(con, cfg: dict, schema: list[tuple], row_count: int) -> dict:
    """Confirm the `_has_identity` flag exists and agrees with the identity fields.

    Ingestion adds the flag during the LEFT JOIN. If it were wrong, "no identity
    record" and "identity record with empty fields" would be mixed up, so we
    verify that no identity value appears on a row the flag marks as unmatched.
    """
    flag = cfg["identity_flag_column"]
    types = dict(schema)
    names = [n for n, _ in schema]
    if flag not in types:
        return {"column": flag, "exists": False, "checks": [
            make_check("identity_flag_exists", False, False, "True")]}

    id_cols = identity_columns(cfg, names)
    any_identity = " OR ".join(f"{quote(c)} IS NOT NULL" for c in id_cols) or "FALSE"
    f = quote(flag)
    true_rows, null_rows, leaked, empty = con.execute(
        f"""
        SELECT
            COUNT(*) FILTER (WHERE {f}),
            COUNT(*) - COUNT({f}),
            COUNT(*) FILTER (WHERE NOT {f} AND ({any_identity})),
            COUNT(*) FILTER (WHERE {f} AND NOT ({any_identity}))
        FROM data
        """
    ).fetchone()
    return {
        "column": flag,
        "exists": True,
        "data_type": types[flag],
        "rows_with_identity": true_rows,
        "rows_without_identity": row_count - true_rows - null_rows,
        "identity_coverage": rate(true_rows, row_count),
        "identity_column_count": len(id_cols),
        # Informational: an identity record exists but every identity field is empty.
        "rows_flagged_but_all_identity_fields_null": empty,
        "checks": [
            make_check("identity_flag_exists", True, True, "True"),
            make_check("identity_flag_is_boolean", types[flag].upper() == "BOOLEAN",
                       types[flag], "BOOLEAN"),
            make_check("identity_flag_not_null", null_rows == 0, null_rows, "0"),
            make_check("no_identity_values_without_flag", leaked == 0, leaked,
                       "0 rows with identity values where the flag is false"),
        ],
    }


# --------------------------------------------------------------------------- #
# 7. Columns requiring manual feature review
# --------------------------------------------------------------------------- #
def build_review_list(con, cfg: dict, schema: list[tuple], missing: dict[str, int],
                      row_count: int, label_missingness: dict, constants: dict,
                      categoricals: dict, column_family: dict[str, int]) -> dict:
    """Bring the findings together into a to-do list for a human reviewer.

    The audit does not drop or transform anything. It lists each column that
    needs a decision, with the reason, and leaves the decision to a person.

    Label-dependent missingness is listed once per missingness family, not once
    per column: 134 identity-related columns being missing together is one
    finding, not 134.
    """
    reasons: dict[str, list[str]] = {}

    def add(column: str, reason: str) -> None:
        reasons.setdefault(column, []).append(reason)

    names = [n for n, _ in schema]
    if cfg["id_column"] in names:
        add(cfg["id_column"], "Row identifier; not a feature.")
    if cfg["time_column"] in names:
        add(cfg["time_column"],
            "Raw time index; needed for the temporal split, risky as a direct feature.")
    if cfg["identity_flag_column"] in names:
        add(cfg["identity_flag_column"],
            "Derived during ingestion; confirm it is known at prediction time.")

    for c in names:
        missing_rate = rate(missing[c], row_count)
        if missing_rate >= cfg["review_missing_threshold"]:
            add(c, f"Missing in {missing_rate:.1%} of rows.")
    for r in constants["constant"]:
        add(r["name"], "Constant: a single distinct value.")
    for r in constants["near_constant"]:
        add(r["name"],
            f"Near-constant: one value covers {r['top_value_share_of_non_null']:.2%} "
            "of non-null rows.")
    # Label-dependent missingness is reported once per missingness family, not
    # once per column: columns that are missing together share a single cause.
    flagged_by_family: dict[int, list[dict]] = {}
    for r in label_missingness.get("columns", []):
        if r["flagged"]:
            flagged_by_family.setdefault(column_family[r["name"]], []).append(r)
    for r in categoricals["columns"]:
        if r["high_cardinality"]:
            add(r["name"], f"High-cardinality categorical ({r['distinct_count']} distinct values).")

    numeric = [n for n, t in schema
               if t.upper().startswith(NUMERIC_PREFIXES) and n != cfg["target_column"]]
    if numeric:
        select = ", ".join(f"COUNT(*) FILTER (WHERE {quote(c)} < 0)" for c in numeric)
        for c, negatives in zip(numeric, con.execute(f"SELECT {select} FROM data").fetchone()):
            if negatives:
                add(c, f"Contains {negatives} negative values; confirm they are meaningful.")

    order = {c: i for i, c in enumerate(names)}
    families = []
    for family_id, rows in flagged_by_family.items():
        rows = sorted(rows, key=lambda r: order[r["name"]])
        legit = [r["missing_rate_legit"] for r in rows]
        fraud = [r["missing_rate_fraud"] for r in rows]
        families.append({
            "family_id": family_id,
            "reason": "Missingness differs by fraud label in the training period.",
            "flagged_column_count": len(rows),
            "missing_rate_legit_range": [min(legit), max(legit)],
            "missing_rate_fraud_range": [min(fraud), max(fraud)],
            "largest_gap_fraud_minus_legit": max(
                (r["gap_fraud_minus_legit"] for r in rows), key=abs),
            "columns": [r["name"] for r in rows],
        })
    families.sort(key=lambda f: (-abs(f["largest_gap_fraud_minus_legit"]), f["family_id"]))

    columns = [{"name": c, "reasons": reasons[c]} for c in names if c in reasons]
    return {
        "column_count": len(columns),
        "label_dependent_missingness_family_count": len(families),
        "columns": columns,
        "label_dependent_missingness_families": families,
    }


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def audit_dataset(input_path: Path, output_path: Path, cfg: dict) -> dict:
    """Run every audit section against a Parquet file and save the combined report.

    Args:
        input_path: The Parquet file to audit.
        output_path: Where to write the JSON report.
        cfg: Audit configuration (see `DEFAULT_CONFIG`).

    Returns:
        The full audit report.
    """
    if not input_path.exists():
        raise FileNotFoundError(input_path)

    con = duckdb.connect(database=":memory:")
    try:
        parquet = str(input_path.resolve()).replace("\\", "/").replace("'", "''")
        con.execute(f"CREATE VIEW data AS SELECT * FROM read_parquet('{parquet}')")

        schema = [(r[0], r[1]) for r in con.execute("DESCRIBE SELECT * FROM data").fetchall()]
        names = [n for n, _ in schema]
        row_count = con.execute("SELECT COUNT(*) FROM data").fetchone()[0]

        integrity = audit_integrity(con, cfg, names, row_count)
        if any(c["status"] == "fail" for c in integrity["checks"][:2]):
            report = {"audit_version": AUDIT_VERSION, "integrity": integrity}
        else:
            missing = missing_counts(con, names, row_count)
            stats = value_stats(con, names)
            label_missingness = audit_label_missingness(con, cfg, names)
            patterns, column_family = audit_missing_patterns(
                con, cfg, names, missing, row_count)
            constants = audit_constants(cfg, names, stats, missing, row_count)
            categoricals = audit_categoricals(con, cfg, schema, stats, missing, row_count)
            identity_flag = audit_identity_flag(con, cfg, schema, row_count)
            review = build_review_list(con, cfg, schema, missing, row_count,
                                       label_missingness, constants, categoricals,
                                       column_family)

            all_checks = integrity["checks"] + identity_flag["checks"]
            failed = [c["check"] for c in all_checks if c["status"] == "fail"]
            report = {
                "audit_version": AUDIT_VERSION,
                "input": {
                    "file": input_path.name,
                    "sha256": sha256_of(input_path),
                    "row_count": row_count,
                    "column_count": len(names),
                },
                "config": cfg,
                "summary": {
                    "checks_run": len(all_checks),
                    "checks_failed": len(failed),
                    "failed_checks": failed,
                    "label_missingness_flagged_columns":
                        label_missingness.get("flagged_count", 0),
                    "label_missingness_flagged_families":
                        review["label_dependent_missingness_family_count"],
                    "highly_incomplete_columns": patterns["highly_incomplete_column_count"],
                    "missingness_patterns": patterns["pattern_count"],
                    "missingness_families": patterns["family_count"],
                    "constant_columns": constants["constant_count"],
                    "near_constant_columns": constants["near_constant_count"],
                    "categorical_columns": categoricals["column_count"],
                    "has_identity_flag_exists": identity_flag["exists"],
                    "columns_requiring_manual_review": review["column_count"],
                },
                "integrity": integrity,
                "missingness_by_label": label_missingness,
                "missingness_patterns": patterns,
                "constant_columns": constants,
                "categorical_summaries": categoricals,
                "identity_flag": identity_flag,
                "manual_review": review,
            }
    finally:
        con.close()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def load_config(path: Path | None) -> dict:
    """Start from the defaults and apply overrides from a JSON file, if one is given.

    An unknown key is an error: a mistyped threshold name should not be
    silently ignored while the default stays in force.
    """
    cfg = dict(DEFAULT_CONFIG)
    if path is not None:
        overrides = json.loads(path.read_text(encoding="utf-8"))
        unknown = sorted(set(overrides) - set(cfg))
        if unknown:
            raise ValueError(f"Unknown audit config keys: {unknown}")
        cfg.update(overrides)
    return cfg


def main() -> int:
    """Command-line entry point. Returns the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path,
                        default=Path("data/processed/fraud_train.parquet"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/data_audit.json"))
    parser.add_argument("--config", type=Path, default=None,
                        help="Optional JSON file overriding the default audit thresholds.")
    args = parser.parse_args()

    report = audit_dataset(args.input, args.output, load_config(args.config))

    summary = report.get("summary")
    if summary is None:
        print("Audit stopped: basic integrity checks failed.")
        print(f"Audit saved to: {args.output}")
        return 1

    print(f"Rows: {report['input']['row_count']:,}   Columns: {report['input']['column_count']}")
    print(f"Checks: {summary['checks_run'] - summary['checks_failed']}/{summary['checks_run']} passed")
    for name in summary["failed_checks"]:
        print(f"  FAILED: {name}")
    print(f"Missingness: {summary['missingness_patterns']} exact patterns in "
          f"{summary['missingness_families']} families; "
          f"{summary['highly_incomplete_columns']} highly incomplete columns")
    print(f"Label-dependent missingness: {summary['label_missingness_flagged_columns']} columns "
          f"in {summary['label_missingness_flagged_families']} families")
    print(f"Constant: {summary['constant_columns']}   "
          f"Near-constant: {summary['near_constant_columns']}")
    print(f"Categorical columns: {summary['categorical_columns']}")
    print(f"_has_identity exists: {summary['has_identity_flag_exists']}")
    print(f"Columns requiring manual review: {summary['columns_requiring_manual_review']}")
    print(f"Audit saved to: {args.output}")
    return 1 if summary["checks_failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
