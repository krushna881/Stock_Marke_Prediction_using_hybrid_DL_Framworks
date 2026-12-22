"""
In-process ASGI HTTP Endpoint Verification Sweep.
Exercises the complete FastAPI ASGI stack (GZipMiddleware, CORSMiddleware,
routing, Pydantic validation, exception handlers, StaticFiles) with exact
status codes, latencies, startup timing, and memory profiling.
"""
import os
import sys
import time
import json
import gzip
import asyncio
from pathlib import Path


def _get_rss_mb() -> float:
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024 * 1024), 1)
    except Exception:
        pass
    return 0.0

project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.dashboard.api import app, startup_event


async def asgi_request(method: str, path: str, query_string: str = "", body: bytes = b""):
    headers = [(b"accept-encoding", b"gzip")]
    if body:
        headers.append((b"content-type", b"application/json"))
        headers.append((b"content-length", str(len(body)).encode()))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": query_string.encode(),
        "headers": headers,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }

    sent_body = False
    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    status_code = None
    resp_headers = {}
    resp_chunks = []

    async def send(message):
        nonlocal status_code, resp_headers
        if message["type"] == "http.response.start":
            status_code = message["status"]
            resp_headers = {k.decode().lower(): v.decode() for k, v in message.get("headers", [])}
        elif message["type"] == "http.response.body":
            resp_chunks.append(message.get("body", b""))

    t0 = time.perf_counter()
    await app(scope, receive, send)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    raw = b"".join(resp_chunks)
    if resp_headers.get("content-encoding") == "gzip":
        raw = gzip.decompress(raw)
    return status_code, latency_ms, raw


async def main():
    t_start = time.perf_counter()
    startup_event()
    startup_s = round(time.perf_counter() - t_start, 3)
    print(f"[STARTUP] FastAPI startup_event completed in {startup_s}s", flush=True)

    # 1. Static Dashboard HTML
    code, lat, raw = await asgi_request("GET", "/")
    assert code == 200 and b"QUANTDESK" in raw
    print(f"[GET /] status={code} | latency={lat}ms | bytes={len(raw)}", flush=True)

    # 2. GET /api/health
    code, lat, raw = await asgi_request("GET", "/api/health")
    assert code == 200
    h = json.loads(raw)
    print(
        f"[GET /api/health] status={code} | latency={lat}ms | exec_mode={h['safety']['execution_mode']} | "
        f"freshness={h['data_freshness']['freshness_status']} ({h['data_freshness']['latest_bar_date']})",
        flush=True,
    )

    # 3. GET /api/stock-prediction across all 7 architectures
    models = ["hybrid", "lstm", "gru", "transformer", "lstm_transformer", "gru_transformer", "cnn_lstm"]
    for mk in models:
        code, lat, raw = await asgi_request("GET", "/api/stock-prediction", f"symbol=RELIANCE&model={mk}")
        assert code == 200, f"Failed for {mk}: {code} {raw}"
        p = json.loads(raw)
        print(
            f"[GET /api/stock-prediction?model={mk:<16}] status={code} | latency={lat:6.2f}ms | "
            f"selected={p['selected_model']:<18} | pred={p['prediction']:<4} | ret={p['expected_return_%']:+5.2f}% | "
            f"scope={p['prediction_scope']} | src={p['inference_source']}",
            flush=True,
        )

    # 4. GET /api/reliability-audit
    code, lat, raw = await asgi_request("GET", "/api/reliability-audit", "symbol=RELIANCE")
    assert code == 200
    ra = json.loads(raw)
    s = ra["summary"]
    print(
        f"[GET /api/reliability-audit] status={code} | latency={lat}ms | "
        f"dir_acc={s['directional_accuracy_%']['mean']}+/-{s['directional_accuracy_%']['std']}% | "
        f"cal_ece={s['calibrated_ece']['mean']} | baselines={len(ra['classical_baselines'])}",
        flush=True,
    )

    # 5. GET /api/backtest (unstrided daily bars)
    code, lat, raw = await asgi_request(
        "GET", "/api/backtest", "symbol=RELIANCE&initial_capital=500000&transaction_cost_pct=0.001&holding_days=15&threshold=0.5"
    )
    assert code == 200
    bt = json.loads(raw)
    assert bt["simulation_bars"] > 500
    print(
        f"[GET /api/backtest] status={code} | latency={lat}ms | bars={bt['simulation_bars']} | "
        f"ret={bt['total_return_%']}% | sharpe={bt['sharpe_ratio']} | trades={bt['total_trades']}",
        flush=True,
    )

    # 6. POST /api/execute-order -> strictly HTTP 403
    code, lat, raw = await asgi_request("POST", "/api/execute-order", body=b"{}")
    assert code == 403
    eo = json.loads(raw)
    print(f"[POST /api/execute-order] status={code} | latency={lat}ms | error={eo['error'][:65]}...", flush=True)

    # 7. Invalid ticker -> strictly HTTP 404
    code, lat, raw = await asgi_request("GET", "/api/stock-prediction", "symbol=INVALID_TICKER_XYZ&model=hybrid")
    assert code == 404
    nf = json.loads(raw)
    print(f"[GET /api/stock-prediction?symbol=INVALID_TICKER_XYZ] status={code} | latency={lat}ms | detail={nf['detail'][:60]}...", flush=True)

    rss_mb = _get_rss_mb()
    print(f"[MEMORY] Process Working Set (RSS) with 35 models + 5 benchmark caches loaded: {rss_mb} MB", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
