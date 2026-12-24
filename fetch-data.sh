#!/bin/sh
set -eu
mkdir -p .data
uci=https://archive.ics.uci.edu
fetch() {
    if [ ! -f ".data/$1" ]; then
        curl -fL --retry 2 "$uci/$2" -o ".data/$1.part"
        mv ".data/$1.part" ".data/$1"
    fi
}
fetch occupancy-detection.zip 'static/public/357/occupancy%2Bdetection.zip'
fetch room-occupancy-estimation.zip 'static/public/864/room%2Boccupancy%2Bestimation.zip'
fetch sonar.all-data ml/machine-learning-databases/undocumented/connectionist-bench/sonar/sonar.all-data
fetch ionosphere.data ml/machine-learning-databases/ionosphere/ionosphere.data
fetch banknote.txt ml/machine-learning-databases/00267/data_banknote_authentication.txt
shasum -a 256 -c datasets.sha256
