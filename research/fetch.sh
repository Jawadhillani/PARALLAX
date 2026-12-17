#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p data
cd data
for date in 160224 160226 160422 160906; do
  seq=${date}_haggling1
  if [ "$date" = 160906 ]; then seq=160906_pizza1; fi
  base=http://domedb.perception.cs.cmu.edu/webdata/dataset/$seq
  for f in calibration_$seq.json hdPose3d_stage1_coco19.tar; do
    test -s "${seq}_$f" || curl -fsS --retry 3 "$base/$f" -o "${seq}_$f"
  done
  for cam in 00 06; do
    file=${date}_$cam.mp4
    if [ ! -f "$file" ]; then
      curl -fsS --max-filesize 130000000 --retry 3 --range 0-129999999 "$base/videos/hd_shared_crf20/hd_00_$cam.mp4" -o "$file.part"
      test "$(wc -c < "$file.part")" -eq 130000000
      mv "$file.part" "$file"
    fi
  done
done
