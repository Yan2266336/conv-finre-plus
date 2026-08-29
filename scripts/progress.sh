#!/usr/bin/env bash
# Progress of the Conv-FinRe+ generation runs.
# Usage:  bash scripts/progress.sh  [-w]     (-w watches, refreshing every 30s)
cd "$(dirname "$0")/.." || exit 1

# The pid of the run for this architecture, if one is going. Matching on the
# config path keeps the two arms apart, and requiring a python process keeps
# any shell that merely mentions the module out of the answer.
run_pid() {
  ps -eo pid,comm,args --no-headers 2>/dev/null \
    | awk -v cfg="real_$1.yaml" \
          '$2 ~ /^python/ && index($0, "generation.cli") && index($0, cfg) { print $1; exit }'
}

show() {
  printf '%s  Conv-FinRe+ generation\n' "$(date '+%H:%M:%S')"
  local any_running=0
  for arch in single_agent multi_agent; do
    local d="outputs/cfp/$arch/real_$arch"
    local log="/tmp/gen_${arch%%_*}.log"
    local pid n state started
    pid=$(run_pid "$arch")

    if [ -n "$pid" ]; then
      any_running=1
      # A re-run overwrites last time's files one at a time, so counting all of
      # them reports 42/42 from the first second. Only what this process wrote
      # is its progress.
      started=$(ps -o lstart= -p "$pid" 2>/dev/null)
      n=$(find "$d" -name 'User_*.json' -newermt "$started" 2>/dev/null | wc -l)
      if [ "$n" -eq 0 ]; then
        state="进行中，尚未产出"
      else
        local first elapsed remain
        first=$(find "$d" -name 'User_*.json' -newermt "$started" -printf '%T@ %p\n' \
                2>/dev/null | sort -n | head -1 | cut -d' ' -f2-)
        elapsed=$(( $(date +%s) - $(stat -c %Y "$first") ))
        remain=$(( elapsed * (42 - n) / (n>0?n:1) ))
        state="进行中，约剩 $(( remain / 60 )) 分钟"
      fi
    else
      n=$(ls "$d"/User_*.json 2>/dev/null | wc -l)
      # RUN_CONFIG.txt is written once, at the very end, so it describes the
      # last run that *finished*. A run that died part-way leaves it untouched
      # and its own newer files beside it, which reads as a clean finish under
      # the previous run's duration.
      local newest=0 stamp=0
      if [ "$n" -gt 0 ]; then
        newest=$(find "$d" -name 'User_*.json' -printf '%T@\n' | sort -n | tail -1 | cut -d. -f1)
      fi
      if [ -f "$d/RUN_CONFIG.txt" ]; then
        stamp=$(stat -c %Y "$d/RUN_CONFIG.txt")
      fi
      if [ -f "$d/RUN_CONFIG.txt" ] && [ "$newest" -le "$stamp" ]; then
        state="完成 $(grep -m1 '^duration' "$d/RUN_CONFIG.txt" | cut -d: -f2- | xargs)"
      elif [ -f "$d/RUN_CONFIG.txt" ]; then
        # Files newer than RUN_CONFIG belong to a run that never wrote one.
        # Whether it failed or was stopped on purpose is only knowable from
        # the log: an abandoned run leaves no error behind.
        local done_n
        done_n=$(find "$d" -name 'User_*.json' -newer "$d/RUN_CONFIG.txt" | wc -l)
        n=$done_n
        if [ -f "$log" ] && grep -qE "Error|Exception|Traceback" "$log"; then
          state="!! 中断于 $done_n/42"
        else
          state="上次完成 $(grep -m1 '^duration' "$d/RUN_CONFIG.txt" | cut -d: -f2- | xargs)（另有 $done_n 份更新的产出，来自一次未跑完的运行）"
        fi
      elif [ "$n" -eq 0 ]; then
        state="尚未产出"
      else
        state="!! 中断于 $n/42"
      fi
    fi

    local bar; bar=$(printf '%*s' "$(( n * 30 / 42 ))" '' | tr ' ' '#')
    printf '  %-13s [%-30s] %2d/42  %s\n' "$arch" "$bar" "$n" "$state"
    if [ "${state:0:2}" = "!!" ] && [ -f "$log" ]; then
      printf '     原因: %s\n' \
        "$(grep -oE '(Error code: [0-9]+[^,}]*|[A-Za-z]*Error: .*)' "$log" | tail -1 | cut -c1-110)"
      printf '     续跑: PYTHONPATH=./src python -m conv_finre_plus.generation.cli --config configs/generation/real_%s.yaml\n' "$arch"
      printf '           (已完成的 %d 人走缓存，只补剩下的)\n' "$n"
    fi
  done
  if [ "$any_running" -eq 0 ]; then printf '  (当前没有生成进程在跑)\n'; fi
}

if [ "$1" = "-w" ]; then
  while true; do clear; show; sleep 30; done
else
  show
fi
