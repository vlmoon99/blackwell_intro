#!/bin/bash
# Stop container $1 if free memory falls below ${MIN_GB:-15} GB, before earlyoom picks a victim. Logs every 30 s.
while docker ps -q -f name=^$1$ | grep -q . || [ ${started:-0} = 0 ]; do
  docker ps -q -f name=^$1$ | grep -q . && started=1
  a=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  echo "$(date +%T) available ${a} GB"
  if [ "$a" -lt "${MIN_GB:-15}" ]; then echo "below ${MIN_GB:-15} GB: stopping $1"; docker rm -f $1; break; fi
  sleep ${STEP:-30}
done
