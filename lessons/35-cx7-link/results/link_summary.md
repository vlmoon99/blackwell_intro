### The CX7 link between two Sparks, measured

| path                                 |   Gb/s |   GB/s |   small-message latency (µs) |
|--------------------------------------|--------|--------|------------------------------|
| RDMA write, 1 rail, best size        | 107.50 |  13.44 |                         1.90 |
| RDMA write, both rails at once (sum) | 193.61 |  24.20 |                              |
| TCP, one stream, python sockets      |  16.30 |   2.04 |                              |
| ping (kernel ICMP round trip ÷ 2)    |        |        |                       467.00 |
