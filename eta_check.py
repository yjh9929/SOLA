#!/usr/bin/env python3
import os, re, sys, datetime as dt

# 로그 파일 경로 직접 지정
LOG = "/root/SOLA/track_generation/logs/generate_tokens_grid_2025-08-27_07-59.log"
SHIFT_HOURS = 9   # 서버시간보다 현지시간이 +9시간 빠른 경우

ts_pat   = re.compile(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]")
vid_pat  = re.compile(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\].*VIDEO .* \[(\d+)\s*/\s*(\d+)\]")
init_pat = re.compile(r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\].*Init state:")

def parse_ts(s): return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S")

if not os.path.isfile(LOG):
    print("! 로그 파일 없음:", LOG); sys.exit(1)

start_ts = None
last_ts  = None
done = total = None

with open(LOG,'r',errors='ignore') as f:
    for line in f:
        m = init_pat.search(line)
        if m and start_ts is None:
            start_ts = parse_ts(m.group(1))
        m2 = vid_pat.search(line)
        if m2:
            last_ts = parse_ts(m2.group(1))
            done = int(m2.group(2)); total = int(m2.group(3))
        if start_ts is None:
            m3 = ts_pat.search(line)
            if m3: start_ts = parse_ts(m3.group(1))

if not (start_ts and last_ts and done and total):
    print("! 로그에서 진행 정보를 못 찾음")
    sys.exit(1)

elapsed_min = max((last_ts - start_ts).total_seconds() / 60.0, 1e-6)
rate_vpm = done / elapsed_min
remaining = max(total - done, 0)

eta_min = remaining / rate_vpm if rate_vpm > 0 else float("inf")
eta_server = last_ts + dt.timedelta(minutes=eta_min)
eta_local  = eta_server + dt.timedelta(hours=SHIFT_HOURS)

def fmt(td_min):
    m = int(round(td_min))
    h, m = divmod(m, 60)
    d, h = divmod(h, 24)
    return (f"{d}d " if d else "") + (f"{h}h " if h else "") + f"{m}m"

print(f"Progress: {done}/{total} ({done/total*100:.2f}%)")
print(f"Elapsed:  {2361.4 + elapsed_min:.1f} min  |  Speed: {rate_vpm:.2f} videos/min")
print(f"Remain:   {remaining} videos   |  ETA in ~{fmt(eta_min)}")
print(f"Finish (server): {eta_server.strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Finish (local +{SHIFT_HOURS:.1f}h): {eta_local.strftime('%Y-%m-%d %H:%M:%S')}")