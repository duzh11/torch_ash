import os
from datetime import datetime
import random
os.system("ulimit -n 4096")
current_time = datetime.now().strftime("%Y%m%d-%H%M%S")
port = random.randint(10000, 30000)

# scannetpp_scenes = ['8b5caf3398', '0a184cf634', '13c3e046d7', '5fb5d2dbf2']
scannetpp_scenes = ['8b5caf3398', '0a184cf634']

for scene in scannetpp_scenes:
    if scene in ['5fb5d2dbf2', '578511c8a9']:
        os.system(f"python demo/train_scene_recon_pruned_mlp.py --path ./Data/{scene}/samples --depth_type sensor --exps {current_time} --voxel_size 0.02 --num_grids 100000 --feature_dim 8 --x_multires 2")
    else:
        os.system(f"python demo/train_scene_recon_pruned_mlp.py --path ./Data/{scene}/samples --depth_type sensor --exps {current_time} --voxel_size 0.015 --num_grids 100000 --feature_dim 8 --x_multires 2")