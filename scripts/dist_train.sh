#!/usr/bin/env bash

GPUS=$1
CONFIG=$2
PORT=${PORT:-4326}

# usage
if [ $# -lt 2 ] ;then
    echo "usage:"
    echo "./scripts/dist_train.sh [number of gpu] [path to option file]"
    exit
fi
# Optional:
# export CUDA_VISIBLE_DEVICES=0,1,2,3

PYTHONPATH="$(dirname $0)/..:${PYTHONPATH}" \
python -m torch.distributed.launch --nproc_per_node=$GPUS --master_port=$PORT \
    basicsr/train.py -opt $CONFIG --launcher pytorch ${@:3} --auto_resume
