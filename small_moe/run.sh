#!/bin/sh
# oom_score_adj: if memory runs out, end this app first, not Home Assistant.
echo 500 > /proc/self/oom_score_adj 2>/dev/null || true
exec python3 -u /app/server.py
