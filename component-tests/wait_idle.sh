#!/bin/bash
# Wait until other processes use fewer than 3 cores for 6 consecutive seconds, at most $1 seconds.
st() { awk '/^cpu /{print $2+$3+$4+$7+$8}' /proc/stat; }
y=0; for i in $(seq $(( $1 / 2 ))); do a=$(st); sleep 2; [ $(( $(st) - a )) -lt 600 ] && y=$((y+1)) || y=0; [ $y -ge 3 ] && exit 0; done; exit 1
