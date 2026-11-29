#!/bin/bash
log=agent-results/raw/PARALLAX-009/formal-full-warm.log
out=agent-results/raw/PARALLAX-009/phase-events.tsv
n=$(wc -l < "$log")
printf "epoch\tutc\tevent\tline\n" > "$out"
while ps -p 3283711 >/dev/null 2>&1; do
  m=$(wc -l < "$log")
  if [ "$m" -gt "$n" ]; then
    tail -n +$((n+1)) "$log" | while IFS= read -r line; do
      case "$line" in
        *PASSED*|*FAILED*|*ERROR*|*"PASSED"*|*"FAILED"*|*"ERROR"*|*"tests/"*"%"*)
          printf "%s\t%s\t%s\t%s\n" "$(date +%s)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "progress" "$line" >> "$out" ;;
      esac
    done
    n=$m
  fi
  sleep 1
done
printf "%s\t%s\t%s\t%s\n" "$(date +%s)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "process_exit" "pid 3283711 gone" >> "$out"
