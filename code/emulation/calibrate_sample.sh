#!/bin/bash
# Fast sample-based mobility summary using awk (C-fast, no per-line Python).
# Streams the gzip, takes the first $1 lines, and reports:
#   - distinct source computers (scale)
#   - distinct (src,dst) pairs (lateral-movement proxy)
#   - logon-type histogram (skill proxy)
# auth.txt fields: $3=src_computer $4=dst_computer $6=logon_type $7=orientation
zcat "$2" | head -n "$1" | awk -F, '
{
  src=$4; dst=$5; lt=$7;
  if (src != "" && dst != "") { pair[src "," dst]=1; srccount[src]=1 }
  ltcount[lt]++
  n++
}
END {
  print "events sampled:", n
  print "distinct source computers:", length(srccount)
  print "distinct (src,dst) pairs:", length(pair)
  for (k in ltcount) print "logon_type", k, "count", ltcount[k]
}'
