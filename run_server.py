import uvicorn

if __name__ == "__main__":
    print("Starting NSE Quant Dashboard on http://127.0.0.1:8000")
    uvicorn.run("src.dashboard.api:app", host="127.0.0.1", port=8000, reload=False)
