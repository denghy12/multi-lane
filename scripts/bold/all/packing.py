"""Placement by measured resident memory and projected peaks, in MiB."""
FLOOR=16000
GUARD=2100
CEILING=21950
TOWER=2300
# First element is steady memory, second allows for later tasks/replay.
MEM=dict(benet_ft=(18000,19300),cocoer_ft=(15800,18200),ours=(9800,14000),
         emot_net_ccim_ft=(1200,TOWER),emot_net_ft=(1800,3500),multi_lane=(2450,3500),
         csc=(7800,9300),krt=(6700,11000),l3a=(7100,8500),derpp=(9400,13300),
         er=(6800,9800),prs=(6800,9800),agcn=(3600,4900),ewc=(5800,7200),
         finetune=(5100,6200),lwf=(5500,6600),emotionclip_ft=(3600,6400))


def costs(key):
    return (8600,9800) if key.startswith('joint26/') else MEM[key.split('/')[1]]


def choose(active,eligible,used,free,durations,reserve=0):
    if used>FLOOR or len(active)>=3 or (not active and used>700):
        return None
    if any(k.endswith(('/benet_ft','/cocoer_ft')) for k in active):
        return None
    peak=max(used,sum(costs(k)[1] for k in active))+reserve
    choices=[]
    for k in eligible:
        estimate,cap=costs(k)
        if cap+peak>CEILING or cap+GUARD+reserve>free:
            continue
        if active and k.endswith(('/benet_ft','/cocoer_ft')):
            continue
        if not active or all(x.endswith('/emot_net_ccim_ft') for x in active):
            rank=(k.startswith('joint26/'),k.endswith('/full'),durations[k])
        else:
            projected=estimate+used
            rank=(projected>FLOOR, -abs(projected-17900), durations[k])
        choices.append((rank,k))
    return max(choices)[1] if choices else None
