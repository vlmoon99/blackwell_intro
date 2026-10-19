#!/bin/bash
# Lesson 35 · Step 1: the raw link, no GPU involved. Run on Spark-1; Spark-2 is reached over the link itself.
#   bash lessons/35-cx7-link/link_bench.sh            # ~4 min, writes results/raw/*.txt
# Needs: perftest (ib_write_bw, ib_write_lat, ib_read_lat) on both Sparks, the link configured as
#   rail A: 192.168.177.1 <-> .2 (RDMA device rocep1s0f1), rail B: 192.168.178.1 <-> .2 (roceP2p1s0f1)
set -uo pipefail
cd "$(dirname "$0")"
OUT=results/raw; mkdir -p $OUT
A_LOCAL=192.168.177.1 A_PEER=192.168.177.2 B_LOCAL=192.168.178.1 B_PEER=192.168.178.2
DEV_A=rocep1s0f1 DEV_B=roceP2p1s0f1
SSH="ssh -o BatchMode=yes $A_PEER"

# RoCE v2 GID index that carries a device's IPv4 address (differs per machine).
GIDX='gidx() { local dev=$1 ip=$2 hex i; hex=$(printf "%02x%02x:%02x%02x" ${ip//./ });
  for i in $(seq 0 15); do
    grep -q "ffff:$hex\$" /sys/class/infiniband/$dev/ports/1/gids/$i 2>/dev/null &&
    grep -q "RoCE v2" /sys/class/infiniband/$dev/ports/1/gid_attrs/types/$i 2>/dev/null && { echo $i; return; }
  done; return 1; }'
eval "$GIDX"
GA=$(gidx $DEV_A $A_LOCAL); GB=$(gidx $DEV_B $B_LOCAL)

# perf <tool> <rail a|b> <port> <extra args> : start the server on Spark-2, run the client here
perf() {
  local tool=$1 rail=$2 port=$3; shift 3
  local dev=$DEV_A peer=$A_PEER g=$GA; [ $rail = b ] && { dev=$DEV_B; peer=$B_PEER; g=$GB; }
  $SSH "$GIDX; (timeout 120 $tool -d $dev -x \$(gidx $dev $peer) -p $port $* >/dev/null 2>&1 &); sleep 1"
  timeout 120 $tool -d $dev -x $g -p $port "$@" $peer
}

echo "== ping RTT (kernel TCP/IP stack, rail A)"
ping -c 20 -i 0.2 -q $A_PEER | tail -1 | tee $OUT/ping.txt

echo "== RDMA write bandwidth vs message size, rail A, 1 queue pair"
perf ib_write_bw a 13000 -a -q 1 --report_gbits > $OUT/bw_sizes_q1.txt; tail -4 $OUT/bw_sizes_q1.txt
echo "== RDMA write bandwidth vs message size, rail A, 4 queue pairs"
perf ib_write_bw a 13001 -a -q 4 --report_gbits > $OUT/bw_sizes_q4.txt; tail -4 $OUT/bw_sizes_q4.txt

echo "== both rails at once, 1 MiB messages, 10 s"
perf ib_write_bw a 13002 -s 1048576 -q 4 -D 10 --report_gbits > $OUT/bw_rail_a_both.txt &
perf ib_write_bw b 13003 -s 1048576 -q 4 -D 10 --report_gbits > $OUT/bw_rail_b_both.txt &
wait
grep -A1 "#bytes" $OUT/bw_rail_a_both.txt | tail -1; grep -A1 "#bytes" $OUT/bw_rail_b_both.txt | tail -1

echo "== RDMA latency vs message size, rail A"
perf ib_write_lat a 13004 -a > $OUT/lat_write.txt; sed -n '/#bytes/,$p' $OUT/lat_write.txt | head -8
perf ib_read_lat a 13005 -a > $OUT/lat_read.txt; sed -n '/#bytes/,$p' $OUT/lat_read.txt | head -4

echo "== TCP, one stream over rail A (python sockets, 4 GiB)"
$SSH "(timeout 120 python3 -c '
import socket
s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind((\"$A_PEER\", 13100)); s.listen(1)
c,_=s.accept(); n=0
while True:
    b=c.recv(1<<22)
    if not b: break
    n+=len(b)
' >/dev/null 2>&1 &); sleep 1"
python3 - <<E | tee $OUT/tcp.txt
import socket, time
s = socket.create_connection(("$A_PEER", 13100)); buf = b"x" * (1 << 22); n = 1 << 32
t = time.time(); sent = 0
while sent < n:
    s.sendall(buf); sent += len(buf)
s.close(); dt = time.time() - t
print(f"tcp one stream: {sent / dt * 8 / 1e9:.1f} Gb/s ({sent / 2**30:.0f} GiB in {dt:.1f} s)")
E
cd ../.. && uv run -q lessons/35-cx7-link/parse_link.py
