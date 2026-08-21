#!/usr/bin/env bash
# Progress of the Conv-FinRe+ generation runs.
# Usage:  bash scripts/progress.sh  [-w]     (-w watches, refreshing every 30s)
cd "$(dirname "$0")/.." || exit 1

# Match the python process itself. A plain `pgrep -f` also matches any shell
# whose command line mentions the module -- including the one running this
# script -- so the process name has to be checked too.
alive() {
  ps -eo comm,args --no-headers 2>/dev/null \
    | awk '$1 ~ /^python/ && index($0, "conv_finre_plus.generation.cli") { found = 1 }
           END { exit !found }'
}

show() {
  printf '%s  Conv-FinRe+ generation\n' "$(date '+%H:%M:%S')"
  local running=1; alive || running=0
  for arch in single_agent multi_agent; do
    local d="outputs/cfp/$arch/real_$arch"
    local log="/tmp/gen_${arch%%_*}.log"
    local n; n=$(ls "$d"/User_*.json 2>/dev/null | wc -l)
    local state
    if [ -f "$d/RUN_CONFIG.txt" ]; then
      state="完成 $(grep -m1 '^duration' "$d/RUN_CONFIG.txt" | cut -d: -f2- | xargs)"
    elif [ "$n" -eq 0 ]; then
      state="尚未产出"
    elif [ "$running" -eq 1 ] && [ "$(( $(date +%s) - $(stat -c %Y "$(ls -t "$d"/User_*.json | head -1)") ))" -lt 1800 ]; then
      # Rate comes from this run's own files, so the estimate tracks reality.
      local first elapsed remain
      first=$(ls -tr "$d"/User_*.json | head -1)
      elapsed=$(( $(date +%s) - $(stat -c %Y "$first") ))
      remain=$(( elapsed * (42 - n) / n ))
      state="进行中，约剩 $(( remain / 60 )) 分钟"
    else
      # No process, or no new output for half an hour, and no RUN_CONFIG:
      # the run stopped part-way. Say so, and say why.
      state="!! 中断于 $n/42"
    fi
    local bar; bar=$(printf '%*s' "$(( n * 30 / 42 ))" '' | tr ' ' '#')
    printf '  %-13s [%-30s] %2d/42  %s\n' "$arch" "$bar" "$n" "$state"
    if [ "${state:0:2}" = "!!" ] && [ -f "$log" ]; then
      printf '     原因: %s\n' "$(grep -oE '(Error code: [0-9]+[^,}]*|[A-Za-z]*Error: .*)' "$log" | tail -1 | cut -c1-110)"
      printf '     续跑: PYTHONPATH=./src python -m conv_finre_plus.generation.cli --config configs/generation/real_%s.yaml\n' "$arch"
      printf '           (已完成的 %d 人走缓存，只补剩下的)\n' "$n"
    fi
  done
  if [ "$running" -eq 0 ]; then printf '  (当前没有生成进程在跑)\n'; fi
}

if [ "$1" = "-w" ]; then
  while true; do clear; show; sleep 30; done
else
  show
fi
