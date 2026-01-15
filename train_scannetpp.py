import os
from datetime import datetime
import random
os.system("ulimit -n 4096")
current_time = datetime.now().strftime("%Y%m%d-%H%M%S")
port = random.randint(10000, 30000)

normal_scenes = ['8b5caf3398', '0a184cf634', '13c3e046d7', '1d003b07bd'] + ['260db9cf5a', '8be0cd3817', '6464461276']
large_scenes = ['578511c8a9'] + ['036bce3393', '6f1848d1e3', '281ba69af1']
larger_scenes = ['9460c8889d']
scannetpp_scenes = normal_scenes + large_scenes + larger_scenes

for scene in scannetpp_scenes:
    if scene in large_scenes + larger_scenes:
        os.system(f"python demo/train_scene_recon_pruned.py --path ./Data/{scene}/samples --depth_type sensor --exps {current_time} --voxel_size 0.02 --num_grids 200000 --depth_max 5 --ray_near 0.1 --ray_far 5")
    else:
        os.system(f"python demo/train_scene_recon_pruned.py --path ./Data/{scene}/samples --depth_type sensor --exps {current_time} --voxel_size 0.015 --num_grids 200000 --depth_max 5 --ray_near 0.1 --ray_far 5")
    # os.system(f"python demo/eval_mesh_fusion.py --gt ./Data/{scene}/gt.ply --pred ./logs/{scene}/mesh.ply")
    # os.system(f"python demo/eval_mesh_fusion.py --gt ./Data/{scene}/gt.ply --pred ./logs/{scene}/mesh_pruned.ply")