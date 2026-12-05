import contextlib
import re

import numpy as np
import pandas as pd

# Values that count as "missing" when they make up the whole cell.
_NULL_STRINGS = ['', 'null', 'None', 'NULL', 'NONE', 'nan', 'NaN']

# A string "looks like a date" if it has a - or / separator or a month name.
_DATE_HINT = r'[-/]|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec'

# Characters stripped before trying to read a string as a number.
_NUMERIC_JUNK = r'[$€₹£,\s]'


# ── Helpers ───────────────────────────────────────────────────────────────────
# Speed comes from two exact tricks, so results match the original
# value-by-value cleaner:
#   1. Work on whole columns instead of one value at a time.
#   2. Real data repeats a lot (regions, categories, product names), so each
#      *distinct* string is processed once and the answer is copied to repeats.


def _no_silent_downcasting():
    """Context that disables pandas' silent downcasting on replace().

    pandas 2.x needs this option; in pandas 3 it is already the default and the
    option is deprecated, so fall back to a no-op if it is ever removed.
    """
    try:
        return pd.option_context("future.no_silent_downcasting", True)
    except Exception:
        return contextlib.nullcontext()


def _string_mask(values: np.ndarray) -> np.ndarray:
    """Boolean mask of which elements of an object array are Python strings."""
    if len(values) == 0:
        return np.zeros(0, dtype=bool)
    # Fast path (runs in C): every non-missing value is a string.
    if pd.api.types.infer_dtype(values, skipna=True) == 'string':
        return ~pd.isna(values)
    # Mixed column (e.g. numbers and strings): check each value.
    return np.fromiter((isinstance(v, str) for v in values), dtype=bool, count=len(values))


def _per_distinct_string(strings: np.ndarray, fn) -> np.ndarray:
    """Run fn on each distinct string once and spread the results back.

    `strings` must contain only Python strings. `fn` receives an object-dtype
    Series, so pandas .str methods use Python's own re/str rules.
    """
    codes, uniques = pd.factorize(strings)
    result = fn(pd.Series(np.asarray(uniques, dtype=object), dtype=object, copy=False))
    return result.to_numpy()[codes]


_NUMERIC_DATE = r'^\s*(\d{1,2})[/.\-](\d{1,2})[/.\-]\d{2,4}\b'


def _guess_dayfirst(strings: np.ndarray) -> bool:
    """Decide whether dates such as 6/12/2016 are day-first or month-first.

    A first number above 12 (31/12/2020) proves day-first; a second number above
    12 (12/31/2020) proves month-first. If the data is ambiguous or
    contradictory, fall back to day-first (the cleaner's original behaviour).
    """
    distinct = pd.Series(pd.unique(strings), dtype=object)
    parts = distinct.str.extract(_NUMERIC_DATE)  # NaN where a value doesn't match
    first = pd.to_numeric(parts[0], errors='coerce')
    second = pd.to_numeric(parts[1], errors='coerce')
    if (second > 12).any() and not (first > 12).any():
        return False
    return True


def _to_datetime_per_distinct(col: pd.Series, all_strings: bool, **kwargs) -> pd.Series:
    """pd.to_datetime(col, **kwargs), parsing each distinct value only once.

    Only used for all-string columns: grouping repeats would treat 1, 1.0 and
    True as one value, which could change results for mixed columns.
    """
    if not all_strings:
        return pd.to_datetime(col, **kwargs)
    codes, uniques = pd.factorize(col)
    if len(uniques) * 2 > len(col):  # few repeats: not worth it
        return pd.to_datetime(col, **kwargs)
    parsed = pd.to_datetime(pd.Series(uniques, dtype=col.dtype), **kwargs)
    if not pd.api.types.is_datetime64_any_dtype(parsed.dtype):
        return pd.to_datetime(col, **kwargs)  # unusual result type: play it safe
    taken = pd.api.extensions.take(parsed.array, codes, allow_fill=True)  # -1 -> NaT
    return pd.Series(taken, index=col.index, name=col.name)


# ── Main entry point ──────────────────────────────────────────────────────────


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans a pandas DataFrame according to specified rules:
    - Replaces empty strings, 'null', 'None' with NaN
    - Strips whitespace from string columns
    - Detects and converts DATE columns, including '01/24', 'Jan-2024'
    - Detects and cleans NUMERIC/CURRENCY columns by stripping symbols and parsing
    - Infers best datatypes using pandas

    Columns are addressed by position, so duplicate column names and any kind
    of index are handled safely.
    """
    df_clean = df.copy()

    # 🔹 NULL HANDLING (1/2): exact null-like strings -> NaN, in every column
    with _no_silent_downcasting():
        df_clean = df_clean.replace(_NULL_STRINGS, np.nan)

    for i in range(df_clean.shape[1]):
        col = df_clean.iloc[:, i]

        if not (col.dtype == 'object' or col.dtype == 'string'):
            # 🔹 NULL HANDLING (2/2) for non-text columns (e.g. categorical)
            with _no_silent_downcasting():
                df_clean.isetitem(i, col.replace(r'^\s*$', np.nan, regex=True))
            continue

        # 🔹 NULL HANDLING (2/2): whitespace-only strings -> NaN
        values = col.to_numpy(dtype=object, copy=True)
        is_str = _string_mask(values)
        if is_str.any():
            str_pos = np.flatnonzero(is_str)
            blank = _per_distinct_string(values[str_pos], lambda s: s.str.strip() == '').astype(bool)
            if blank.any():
                values[str_pos[blank]] = np.nan
                col = pd.Series(values, index=col.index, dtype=col.dtype, name=col.name)

        # 🔹 STRING CLEANING: Strip leading/trailing spaces.
        # Kept as a per-value apply on purpose: it is cheap, and pandas re-infers
        # the column's dtype here exactly as the original cleaner did.
        col = col.apply(lambda x: x.strip() if isinstance(x, str) else x)
        df_clean.isetitem(i, col)

        values = col.to_numpy(dtype=object)
        n_valid = int((~pd.isna(values)).sum())
        if n_valid == 0:
            continue
        is_str = _string_mask(values)

        # 🔹 DATE CLEANING
        if is_str.any():
            looks_like_date = _per_distinct_string(
                values[is_str], lambda s: s.str.lower().str.contains(_DATE_HINT, regex=True)
            ).astype(bool)
            if looks_like_date.mean() > 0.5:
                all_strings = int(is_str.sum()) == n_valid

                # Try general parsing first. Day-first vs month-first is read
                # from the data, so US dates like 6/16/2016 parse correctly.
                dayfirst = _guess_dayfirst(values[is_str])
                date_series = _to_datetime_per_distinct(
                    col, all_strings, errors='coerce', dayfirst=dayfirst
                )

                # Try specific format like '01/24' (m/y)
                date_series_my = _to_datetime_per_distinct(
                    col, all_strings, format='%m/%y', errors='coerce'
                )

                # Combine the results preferring whichever parsed successfully
                combined_dates = date_series.fillna(date_series_my)

                # If we successfully parsed at least 50% of the non-null values
                if combined_dates.notna().sum() >= n_valid * 0.5:
                    df_clean.isetitem(i, combined_dates)
                    continue  # Done with this column, go to next

        # 🔹 NUMERIC / CURRENCY CLEANING: remove $, €, ₹, £, commas, spaces
        cleaned = values.copy()
        if is_str.any():
            cleaned[is_str] = _per_distinct_string(
                values[is_str], lambda s: s.str.replace(_NUMERIC_JUNK, '', regex=True)
            )
        try:
            cleaned_col = pd.Series(cleaned, index=col.index, dtype=col.dtype)
        except Exception:
            # Safety net: fall back to the original per-value cleaning.
            cleaned_col = col.apply(
                lambda x: re.sub(_NUMERIC_JUNK, '', x) if isinstance(x, str) else x
            )
        numeric_series = pd.to_numeric(cleaned_col, errors='coerce')

        # Treat as numeric if at least half the non-null values are valid numbers.
        # Invalid ones become NaN automatically via errors='coerce'.
        if numeric_series.notna().sum() >= n_valid * 0.5:
            df_clean.isetitem(i, numeric_series)

    # 🔹 AUTOMATIC TYPE INFERENCE
    df_clean = df_clean.convert_dtypes()

    return df_clean
