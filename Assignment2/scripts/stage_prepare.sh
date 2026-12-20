#!/bin/bash
cd "$(dirname "$0")/.."
python src/common/refine_graphw_sam.py --sam weights/sam2.1_b.pt
python src/common/prepare_tiles.py --workers 4
