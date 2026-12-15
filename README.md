# 55+ Sniper

BTC/ETH 5m + 15m up/down calls from Binance US public klines.
Only 55%+ confidence ranges shown: 6-8, 43, 53-60, 68-72, 83-85 follow, 93+ flip. Rest hidden.

## Run locally
```
pip install -r requirements.txt
python sniper55.py
```
Needs `curl` on PATH. Logs to `backlog.csv` next to the script.
Run every 5 minutes with cron / Task Scheduler:
```
*/5 * * * * cd /path/to/sniper55 && python3 sniper55.py >> sniper.log 2>&1
```

## Publish to web
Wrap `sniper55.py` output in a tiny Flask/FastAPI app, or run it on a VPS / Railway / Render worker on a 5-minute schedule and post output to Telegram/Discord webhook.

Mock log only. Not financial advice. No trades placed.
