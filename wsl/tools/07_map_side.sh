#!/usr/bin/env bash
# Side-by-side PNG (legacy | new) of the raw map.pgm files in a map_rules_* folder; prints cell counts.
D=$1
cd $D
for G in A B; do
  for V in legacy new; do python3 -c "import json;d=json.load(open('${G}_$V/map_info.json'));print('$G $V',d['occupied_cells'],d['free_cells'],d['unknown_cells'])"; done
done
/root/envs/main/bin/python - <<PY
from PIL import Image
for g in 'AB':
    a=Image.open(f'{g}_legacy/map.pgm'); b=Image.open(f'{g}_new/map.pgm')
    w=a.width+b.width+10; h=max(a.height,b.height)
    c=Image.new('L',(w,h),128); c.paste(a,(0,0)); c.paste(b,(a.width+10,0))
    c=c.resize((w*3,h*3),Image.NEAREST); c.save(f'side_{g}.png')
PY
mkdir -p /mnt/c/Users/17664/research_ws/wsl/tmp && cp side_A.png side_B.png /mnt/c/Users/17664/research_ws/wsl/tmp/
