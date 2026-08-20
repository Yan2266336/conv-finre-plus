#!/usr/bin/env bash
# Progress of the Conv-FinRe+ generation runs.
# Usage:  bash scripts/progress.sh  [-w]     (-w watches, refreshing every 30s)
cd "$(dirname "$0")/.." || exit 1

show() {
  printf '%s\n' "$(date '+%H:%M:%S')  Conv-FinRe+ generation"
  for arch in single_agent multi_agent; do
    d="outputs/cfp/$arch/real_$arch"
    n=$(ls "$d"/User_*.json 2>/dev/null | wc -l)
    if [ -f "$d/RUN_CONFIG.txt" ]; then
      state="完成 $(grep -m1 '^duration' "$d/RUN_CONFIG.txt" | cut -d: -f2- | xargs)"
    elif [ "$n" -gt 0 ]; then
      # Rate comes from this run's own files, so the estimate tracks reality.
      first=$(ls -tr "$d"/User_*.json | head -1)
      elapsed=$(( $(date +%s) - $(stat -c %Y "$first") ))
      remain=$(( elapsed * (42 - n) / n ))
      state="进行中，约剩 $(( remain / 60 )) 分钟"
    else
      state="尚未产出"
    fi
    bar=$(printf '%*s' "$(( n * 30 / 42 ))" '' | tr ' ' '#')
    printf '  %-13s [%-30s] %2d/42  %s\n' "$arch" "$bar" "$n" "$state"
  done
  running=$(pgrep -f 'generation.cli --config' | wc -l)
  if [ "$running" -eq 0 ]; then printf '  (没有生成进程在跑)\n'; fi
}

if [ "$1" = "-w" ]; then
  while true; do clear; show; sleep 30; done
else
  show
fi
