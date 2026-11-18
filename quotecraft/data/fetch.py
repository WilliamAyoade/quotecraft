"""Stream option and hedge files, keep a small Parquet cache.

Raw files are never written. Each response is gunzipped in memory and filtered
down to BTC options with 1 to 30 days to expiry, |log(K/F)| <= 0.3, and option
quote rows whose best bid or ask changed. The hedge book keeps top-of-book
changes only.

One file at a time. Ten seconds between files. A 429 waits 60 seconds and is
retried up to five times. The cache cap is 400 MB.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import shutil
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime
from pathlib import Path

import numpy as np

from quotecraft.config import (
    CACHE_CAP_BYTES,
    DAYS,
    DTE_MAX,
    DTE_MIN,
    MIN_FREE_BYTES,
    MONEYNESS_MAX,
    TARDIS_429_TRIES,
    TARDIS_429_WAIT_S,
    TARDIS_GAP_S,
    parse_day,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
UA = "quotecraft"
_LAST_REQ = 0.0

VENUES = (
    {
        "name": "okex",
        "note": "primary",
        "files": ("quotes", "trades", "swap", "book"),
        "url": {
            "quotes": "https://datasets.tardis.dev/v1/okex-options/quotes/{y}/{m}/01/OPTIONS.csv.gz",
            "trades": "https://datasets.tardis.dev/v1/okex-options/trades/{y}/{m}/01/OPTIONS.csv.gz",
            "swap": "https://datasets.tardis.dev/v1/okex-swap/trades/{y}/{m}/01/BTC-USD-SWAP.csv.gz",
            "book": "https://datasets.tardis.dev/v1/okex-swap/book_snapshot_5/{y}/{m}/01/BTC-USD-SWAP.csv.gz",
        },
        "parser": "okx",
    },
    {
        "name": "binance-european-options",
        "note": "fallback 1",
        "files": ("quotes", "trades", "swap", "book"),
        "url": {
            "quotes": "https://datasets.tardis.dev/v1/binance-european-options/quotes/{y}/{m}/01/OPTIONS.csv.gz",
            "trades": "https://datasets.tardis.dev/v1/binance-european-options/trades/{y}/{m}/01/OPTIONS.csv.gz",
            "swap": "https://datasets.tardis.dev/v1/binance-futures/trades/{y}/{m}/01/BTCUSDT.csv.gz",
            "book": "https://datasets.tardis.dev/v1/binance-futures/book_snapshot_5/{y}/{m}/01/BTCUSDT.csv.gz",
        },
        "parser": "binance",
    },
    {
        "name": "deribit",
        "note": "fallback 2, same venue family as another options study",
        "files": ("quotes", "trades", "swap", "book"),
        "url": {
            "quotes": "https://datasets.tardis.dev/v1/deribit/quotes/{y}/{m}/01/OPTIONS.csv.gz",
            "trades": "https://datasets.tardis.dev/v1/deribit/trades/{y}/{m}/01/OPTIONS.csv.gz",
            "swap": "https://datasets.tardis.dev/v1/deribit/trades/{y}/{m}/01/BTC-PERPETUAL.csv.gz",
            "book": "https://datasets.tardis.dev/v1/deribit/book_snapshot_5/{y}/{m}/01/BTC-PERPETUAL.csv.gz",
        },
        "parser": "deribit",
    },
)


def _log(msg: str) -> None:
    print(msg, flush=True)
    for path in (DATA / "fetch.log", Path.home() / "quotecraft" / "work.log"):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(msg + "\n")
        except OSError:
            pass


def cache_bytes() -> int:
    if not DATA.exists():
        return 0
    return sum(p.stat().st_size for p in DATA.rglob("*.parquet"))


def _gap() -> None:
    global _LAST_REQ
    wait = TARDIS_GAP_S - (time.time() - _LAST_REQ)
    if _LAST_REQ and wait > 0:
        _log(f"waiting {wait:.0f}s before the next file")
        time.sleep(wait)


def _open(url: str, follow: bool):
    """Return (status, headers, body_or_None). Does not follow redirects when follow is False."""
    global _LAST_REQ
    _gap()
    for attempt in range(TARDIS_429_TRIES):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        _LAST_REQ = time.time()
        try:
            if not follow:
                opener = urllib.request.build_opener(_NoRedirect())
                resp = opener.open(req, timeout=90)
            else:
                resp = urllib.request.urlopen(req, timeout=180)
            return resp
        except urllib.error.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308) and not follow:
                return exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < TARDIS_429_TRIES:
                retry = TARDIS_429_WAIT_S if exc.code == 429 else 20
                try:
                    body = exc.read().decode("utf-8", "replace")
                    if "retryAfterSeconds" in body:
                        import json
                        retry = max(retry, int(json.loads(body).get("retryAfterSeconds", retry)))
                    _log(f"HTTP {exc.code} body {body[:180]}")
                except Exception:
                    pass
                _log(f"HTTP {exc.code} on attempt {attempt + 1}; sleeping {retry}s")
                time.sleep(min(retry, TARDIS_429_WAIT_S))
                continue
            raise
    raise RuntimeError(f"failed to open {url}")


class _NoRedirect(urllib.request.HTTPErrorProcessor):
    def http_response(self, request, response):
        return response

    https_response = http_response


def probe(url: str) -> tuple[int, int | None]:
    """Status and size in bytes. Size comes from x-dataset-size on the redirect."""
    resp = _open(url, follow=False)
    try:
        code = getattr(resp, "status", None) or getattr(resp, "code", 0)
        headers = resp.headers
        raw = headers.get("x-dataset-size") or headers.get("Content-Length")
        size = int(raw) if raw and raw.isdigit() else None
        if code in (301, 302, 303, 307, 308) and size:
            code = 200
        return int(code), size
    finally:
        resp.close()


def _ymd(day: str) -> tuple[str, str]:
    y, m, _ = day.split("-")
    return y, m


def cmd_sizes(venue_name: str | None) -> int:
    venues = [v for v in VENUES if venue_name is None or v["name"] == venue_name]
    if venue_name is None:
        venues = [VENUES[0]]
    ok = True
    for venue in venues:
        _log(f"venue {venue['name']} ({venue['note']})")
        for day in DAYS:
            y, m = _ymd(day)
            for kind in venue["files"]:
                url = venue["url"][kind].format(y=y, m=m)
                try:
                    code, size = probe(url)
                except Exception as exc:
                    _log(f"{day} {kind} ERROR {exc}")
                    ok = False
                    continue
                mb = f"{size / 1e6:.1f} MB" if size else "unknown"
                flag = "OK" if code == 200 else f"HTTP {code}"
                if code != 200:
                    ok = False
                _log(f"{day} {kind:7} {flag:8} {mb}")
    return 0 if ok else 1


def _parse_okx(symbol: str, day: date):
    # BTC-USD-250307-80000-C
    parts = symbol.split("-")
    if len(parts) != 5 or parts[0] != "BTC" or parts[1] != "USD":
        return None
    if parts[4] not in ("C", "P"):
        return None
    try:
        yy, mm, dd = int(parts[2][0:2]), int(parts[2][2:4]), int(parts[2][4:6])
        expiry = date(2000 + yy, mm, dd)
        strike = float(parts[3])
    except ValueError:
        return None
    dte = (expiry - day).days
    if dte < DTE_MIN or dte > DTE_MAX or strike <= 0:
        return None
    return expiry, strike, parts[4] == "C", dte


_MONTHS = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}


def _parse_binance(symbol: str, day: date):
    # BTC-250301-80000-C
    parts = symbol.split("-")
    if len(parts) != 4 or parts[0] != "BTC" or parts[3] not in ("C", "P"):
        return None
    try:
        yy, mm, dd = int(parts[1][0:2]), int(parts[1][2:4]), int(parts[1][4:6])
        expiry = date(2000 + yy, mm, dd)
        strike = float(parts[2])
    except ValueError:
        return None
    dte = (expiry - day).days
    if dte < DTE_MIN or dte > DTE_MAX or strike <= 0:
        return None
    return expiry, strike, parts[3] == "C", dte


def _parse_deribit(symbol: str, day: date):
    # BTC-7MAR25-80000-C
    parts = symbol.split("-")
    if len(parts) != 4 or parts[0] != "BTC" or parts[3] not in ("C", "P"):
        return None
    token = parts[1]
    try:
        mon = _MONTHS[token[-5:-2].upper()] if not token[:1].isdigit() else None
        # 7MAR25 or 27MAR25
        if token[-3:].isdigit() and token[-5:-2].upper() in _MONTHS:
            yy = int(token[-2:])
            mon = _MONTHS[token[-5:-2].upper()]
            dd = int(token[:-5])
            expiry = date(2000 + yy, mon, dd)
            strike = float(parts[2])
        else:
            return None
    except (ValueError, KeyError):
        return None
    dte = (expiry - day).days
    if dte < DTE_MIN or dte > DTE_MAX or strike <= 0:
        return None
    return expiry, strike, parts[3] == "C", dte


PARSERS = {"okx": _parse_okx, "binance": _parse_binance, "deribit": _parse_deribit}


def _moneyness_ok(strike: float, forward: float) -> bool:
    if forward <= 0 or strike <= 0:
        return False
    return abs(np.log(strike / forward)) <= MONEYNESS_MAX + 1e-12


def _stream_rows(url: str):
    resp = _open(url, follow=True)
    try:
        status = getattr(resp, "status", 200)
        if status == 429:
            raise urllib.error.HTTPError(url, 429, "429", resp.headers, resp)
        gz = gzip.GzipFile(fileobj=resp)
        text = io.TextIOWrapper(gz, encoding="utf-8", newline="")
        reader = csv.reader(text)
        header = next(reader)
        yield header
        n = 0
        for row in reader:
            n += 1
            if n % 2_000_000 == 0:
                _log(f"  read {n:,} rows")
            yield row
        _log(f"  read {n:,} rows total")
    finally:
        resp.close()


def _idx(header: list[str]) -> dict[str, int]:
    return {name: i for i, name in enumerate(header)}


def _f(row, i):
    if i is None or i >= len(row) or row[i] == "":
        return None
    try:
        return float(row[i])
    except ValueError:
        return None


def _i(row, i):
    if i is None or i >= len(row) or row[i] == "":
        return None
    try:
        return int(float(row[i]))
    except ValueError:
        return None


def _side(row, i) -> int:
    if i is None or i >= len(row):
        return 0
    s = row[i].strip().lower()
    if s == "buy":
        return 1
    if s == "sell":
        return -1
    return 0


def _empty_cols(names):
    return {n: [] for n in names}


def _flush(writer, path, schema, buf):
    import pyarrow as pa
    import pyarrow.parquet as pq

    n = len(next(iter(buf.values())))
    if n == 0:
        return writer
    table = pa.table(buf, schema=schema)
    if writer is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = pq.ParquetWriter(path, schema, compression="zstd")
    writer.write_table(table)
    for v in buf.values():
        v.clear()
    return writer


def _finish(writer, path, schema):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if writer is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({c.name: [] for c in schema}, schema=schema), path, compression="zstd")
    else:
        writer.close()


def _schemas():
    import pyarrow as pa

    quotes = pa.schema(
        [
            ("symbol", pa.string()),
            ("ts", pa.int64()),
            ("bid", pa.float64()),
            ("ask", pa.float64()),
            ("bid_sz", pa.float64()),
            ("ask_sz", pa.float64()),
            ("strike", pa.float64()),
            ("expiry", pa.int32()),
            ("is_call", pa.bool_()),
            ("dte", pa.int16()),
        ]
    )
    trades = pa.schema(
        [
            ("symbol", pa.string()),
            ("ts", pa.int64()),
            ("side", pa.int8()),
            ("price", pa.float64()),
            ("amount", pa.float64()),
            ("strike", pa.float64()),
            ("expiry", pa.int32()),
            ("is_call", pa.bool_()),
            ("dte", pa.int16()),
        ]
    )
    swap = pa.schema(
        [
            ("ts", pa.int64()),
            ("side", pa.int8()),
            ("price", pa.float64()),
            ("amount", pa.float64()),
        ]
    )
    book = pa.schema(
        [
            ("ts", pa.int64()),
            ("bid", pa.float64()),
            ("ask", pa.float64()),
            ("bid_sz", pa.float64()),
            ("ask_sz", pa.float64()),
        ]
    )
    return quotes, trades, swap, book


def _guard(day: str) -> bool:
    free = shutil.disk_usage(DATA if DATA.exists() else ROOT).free
    used = cache_bytes()
    _log(f"{day} free {free / 1e6:.0f} MB, cache {used / 1e6:.1f} MB")
    if free < MIN_FREE_BYTES:
        _log(f"STOP not enough free disk ({free / 1e6:.0f} MB) before {day}")
        return False
    if used >= CACHE_CAP_BYTES:
        _log(f"STOP cache cap {CACHE_CAP_BYTES / 1e6:.0f} MB reached before {day}")
        return False
    return True


def _cap_ok(path: Path) -> bool:
    used = cache_bytes()
    if used > CACHE_CAP_BYTES:
        _log(f"STOP cache {used / 1e6:.1f} MB exceeds {CACHE_CAP_BYTES / 1e6:.0f} MB after {path.name}")
        if path.exists():
            path.unlink()
        return False
    return True


def _download_swap(url: str, dest: Path) -> float:
    import pyarrow as pa

    schema = _schemas()[2]
    rows = _stream_rows(url)
    header = next(rows)
    col = _idx(header)
    _log("  swap header " + ",".join(header[:8]))
    buf = _empty_cols(["ts", "side", "price", "amount"])
    prices = []
    writer = None
    tmp = dest.with_suffix(".parquet.tmp")
    if tmp.exists():
        tmp.unlink()
    kept = 0
    for row in rows:
        ts = _i(row, col.get("timestamp"))
        px = _f(row, col.get("price"))
        amt = _f(row, col.get("amount"))
        if ts is None or px is None or px <= 0 or amt is None or amt < 0:
            continue
        sd = _side(row, col.get("side"))
        buf["ts"].append(ts)
        buf["side"].append(sd)
        buf["price"].append(px)
        buf["amount"].append(amt)
        if kept < 5_000_000:
            prices.append(px)
        kept += 1
        if len(buf["ts"]) >= 250_000:
            writer = _flush(writer, tmp, schema, buf)
    writer = _flush(writer, tmp, schema, buf)
    _finish(writer, tmp, schema)
    tmp.replace(dest)
    ref = float(np.median(prices)) if prices else float("nan")
    _log(f"  swap rows {kept:,} median price {ref:.2f} file {dest.stat().st_size / 1e6:.1f} MB")
    return ref


def _download_book(url: str, dest: Path) -> None:
    schema = _schemas()[3]
    rows = _stream_rows(url)
    header = next(rows)
    col = _idx(header)
    _log("  book header " + ",".join(header[:12]))
    bid_i = col.get("bids[0].price", col.get("bid_price"))
    ask_i = col.get("asks[0].price", col.get("ask_price"))
    bs_i = col.get("bids[0].amount", col.get("bid_amount"))
    as_i = col.get("asks[0].amount", col.get("ask_amount"))
    buf = _empty_cols(["ts", "bid", "ask", "bid_sz", "ask_sz"])
    writer = None
    tmp = dest.with_suffix(".parquet.tmp")
    if tmp.exists():
        tmp.unlink()
    last = None
    kept = 0
    for row in rows:
        ts = _i(row, col.get("timestamp"))
        bid = _f(row, bid_i)
        ask = _f(row, ask_i)
        if ts is None or bid is None or ask is None or bid <= 0 or ask <= 0 or ask < bid:
            continue
        bsz = _f(row, bs_i) or 0.0
        asz = _f(row, as_i) or 0.0
        key = (bid, ask)
        if key == last:
            continue
        last = key
        buf["ts"].append(ts)
        buf["bid"].append(bid)
        buf["ask"].append(ask)
        buf["bid_sz"].append(bsz)
        buf["ask_sz"].append(asz)
        kept += 1
        if len(buf["ts"]) >= 250_000:
            writer = _flush(writer, tmp, schema, buf)
    writer = _flush(writer, tmp, schema, buf)
    _finish(writer, tmp, schema)
    tmp.replace(dest)
    _log(f"  book changes {kept:,} file {dest.stat().st_size / 1e6:.1f} MB")


def _download_quotes(url: str, dest: Path, day: date, forward: float, parser) -> int:
    schema = _schemas()[0]
    rows = _stream_rows(url)
    header = next(rows)
    col = _idx(header)
    _log("  quotes header " + ",".join(header[:10]))
    buf = _empty_cols(["symbol", "ts", "bid", "ask", "bid_sz", "ask_sz", "strike", "expiry", "is_call", "dte"])
    writer = None
    tmp = dest.with_suffix(".parquet.tmp")
    if tmp.exists():
        tmp.unlink()
    last: dict[str, tuple[float, float]] = {}
    kept = 0
    for row in rows:
        sym = row[col["symbol"]] if "symbol" in col and col["symbol"] < len(row) else ""
        parsed = parser(sym, day)
        if parsed is None:
            continue
        expiry, strike, is_call, dte = parsed
        if not _moneyness_ok(strike, forward):
            continue
        bid = _f(row, col.get("bid_price"))
        ask = _f(row, col.get("ask_price"))
        if bid is None or ask is None or bid <= 0 or ask <= 0 or ask < bid:
            continue
        key = (bid, ask)
        if last.get(sym) == key:
            continue
        last[sym] = key
        ts = _i(row, col.get("timestamp"))
        if ts is None:
            continue
        buf["symbol"].append(sym)
        buf["ts"].append(ts)
        buf["bid"].append(bid)
        buf["ask"].append(ask)
        buf["bid_sz"].append(_f(row, col.get("bid_amount")) or 0.0)
        buf["ask_sz"].append(_f(row, col.get("ask_amount")) or 0.0)
        buf["strike"].append(strike)
        buf["expiry"].append(expiry.year * 10000 + expiry.month * 100 + expiry.day)
        buf["is_call"].append(is_call)
        buf["dte"].append(dte)
        kept += 1
        if len(buf["ts"]) >= 200_000:
            writer = _flush(writer, tmp, schema, buf)
    writer = _flush(writer, tmp, schema, buf)
    _finish(writer, tmp, schema)
    tmp.replace(dest)
    _log(f"  quote changes {kept:,} file {dest.stat().st_size / 1e6:.1f} MB")
    return kept


def _download_trades(url: str, dest: Path, day: date, forward: float, parser) -> int:
    schema = _schemas()[1]
    rows = _stream_rows(url)
    header = next(rows)
    col = _idx(header)
    _log("  trades header " + ",".join(header[:10]))
    buf = _empty_cols(["symbol", "ts", "side", "price", "amount", "strike", "expiry", "is_call", "dte"])
    writer = None
    tmp = dest.with_suffix(".parquet.tmp")
    if tmp.exists():
        tmp.unlink()
    kept = 0
    for row in rows:
        sym = row[col["symbol"]] if "symbol" in col and col["symbol"] < len(row) else ""
        parsed = parser(sym, day)
        if parsed is None:
            continue
        expiry, strike, is_call, dte = parsed
        if not _moneyness_ok(strike, forward):
            continue
        ts = _i(row, col.get("timestamp"))
        px = _f(row, col.get("price"))
        amt = _f(row, col.get("amount"))
        sd = _side(row, col.get("side"))
        if ts is None or px is None or px <= 0 or amt is None or amt <= 0 or sd == 0:
            continue
        buf["symbol"].append(sym)
        buf["ts"].append(ts)
        buf["side"].append(sd)
        buf["price"].append(px)
        buf["amount"].append(amt)
        buf["strike"].append(strike)
        buf["expiry"].append(expiry.year * 10000 + expiry.month * 100 + expiry.day)
        buf["is_call"].append(is_call)
        buf["dte"].append(dte)
        kept += 1
        if len(buf["ts"]) >= 200_000:
            writer = _flush(writer, tmp, schema, buf)
    writer = _flush(writer, tmp, schema, buf)
    _finish(writer, tmp, schema)
    tmp.replace(dest)
    _log(f"  option trades {kept:,} file {dest.stat().st_size / 1e6:.1f} MB")
    return kept


def _maybe_thin_swap(dest: Path, budget: int = 12_000_000) -> None:
    """If one swap file is past the per-file budget, keep the last trade in each 100 ms."""
    if not dest.exists() or dest.stat().st_size <= budget:
        return
    import pyarrow.parquet as pq

    _log(f"  thinning {dest.name} ({dest.stat().st_size / 1e6:.1f} MB) to 100 ms bars")
    table = pq.read_table(dest)
    ts = table.column("ts").to_numpy()
    if len(ts) == 0:
        return
    # last index in each 100_000 us bucket
    bucket = ts // 100_000
    keep = np.ones(len(ts), dtype=bool)
    keep[:-1] = bucket[:-1] != bucket[1:]
    idx = np.flatnonzero(keep)
    thin = table.take(idx)
    tmp = dest.with_suffix(".parquet.tmp")
    pq.write_table(thin, tmp, compression="zstd")
    tmp.replace(dest)
    _log(f"  thinned swap rows {thin.num_rows:,} file {dest.stat().st_size / 1e6:.1f} MB")


def download_day(venue: dict, day: str) -> bool:
    if not _guard(day):
        return False
    day_dir = DATA / day
    day_dir.mkdir(parents=True, exist_ok=True)
    y, m = _ymd(day)
    parser = PARSERS[venue["parser"]]
    day_d = parse_day(day)
    swap_path = day_dir / "swap.parquet"
    book_path = day_dir / "book.parquet"
    quotes_path = day_dir / "quotes.parquet"
    trades_path = day_dir / "trades.parquet"
    _log(f"=== {day} {venue['name']} ===")
    ref = _download_swap(venue["url"]["swap"].format(y=y, m=m), swap_path)
    _maybe_thin_swap(swap_path)
    if not _cap_ok(swap_path):
        return False
    _download_book(venue["url"]["book"].format(y=y, m=m), book_path)
    if not _cap_ok(book_path):
        return False
    if not np.isfinite(ref) or ref <= 0:
        import pyarrow.parquet as pq

        book = pq.read_table(book_path, columns=["bid", "ask"])
        if book.num_rows:
            mid = 0.5 * (book.column("bid").to_numpy() + book.column("ask").to_numpy())
            ref = float(np.median(mid))
            _log(f"  reference forward from book mid {ref:.2f}")
    if not np.isfinite(ref) or ref <= 0:
        _log(f"STOP no reference price for {day}")
        return False
    nq = _download_quotes(venue["url"]["quotes"].format(y=y, m=m), quotes_path, day_d, ref, parser)
    if not _cap_ok(quotes_path):
        return False
    nt = _download_trades(venue["url"]["trades"].format(y=y, m=m), trades_path, day_d, ref, parser)
    if not _cap_ok(trades_path):
        return False
    _log(f"{day} done quotes {nq:,} trades {nt:,} cache {cache_bytes() / 1e6:.1f} MB")
    return True


def choose_venue() -> dict:
    marker = DATA / "venue.txt"
    if marker.exists():
        name = marker.read_text().strip().splitlines()[0]
        for v in VENUES:
            if v["name"] == name:
                return v
    day = DAYS[0]
    y, m = _ymd(day)
    for venue in VENUES:
        url = venue["url"]["quotes"].format(y=y, m=m)
        try:
            code, size = probe(url)
        except Exception as exc:
            _log(f"venue {venue['name']} probe failed: {exc}")
            continue
        _log(f"venue {venue['name']} quotes probe {code} size {size}")
        if code == 200 and size:
            DATA.mkdir(parents=True, exist_ok=True)
            marker.write_text(venue["name"] + "\n" + venue["note"] + "\n")
            return venue
    raise SystemExit("STOP no venue returned a quotes file. Tried primary and both fallbacks.")


def cmd_data(day: str | None) -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    venue = choose_venue()
    days = [day] if day else list(DAYS)
    for d in days:
        needed = ["quotes.parquet", "trades.parquet", "swap.parquet", "book.parquet"]
        if all((DATA / d / name).exists() for name in needed):
            _log(f"{d} already cached, skipping")
            continue
        ok = download_day(venue, d)
        if not ok:
            _log(f"stopped at {d}")
            return 1
    _log(f"cache {cache_bytes() / 1e6:.1f} MB in {DATA}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fetch and filter the option sample days")
    p.add_argument("--sizes", action="store_true")
    p.add_argument("--day", default=None)
    p.add_argument("--venue", default=None)
    args = p.parse_args(argv)
    if args.sizes:
        return cmd_sizes(args.venue)
    return cmd_data(args.day)


if __name__ == "__main__":
    sys.exit(main())
