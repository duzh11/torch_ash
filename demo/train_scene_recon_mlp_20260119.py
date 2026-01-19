import os

import torch
import torch.nn as nn
import torch.nn.functional as F

import nerfacc

from ash import UnBoundedSparseDenseGrid
import numpy as np
from tqdm import tqdm

import open3d as o3d
from torch.utils.tensorboard import SummaryWriter

from data_provider import ImageDataset, Dataloader
from image_utils import render_info, write_image_lis

from rgbd_fusion import TSDFFusion, get_aabb
from depth_loss import ScaleAndShiftInvariantLoss


class SDFToDensity(nn.Module):
    def __init__(self, min_beta=0.01, init_beta=1):
        super(SDFToDensity, self).__init__()
        self.min_beta = min_beta
        self.beta = nn.Parameter(torch.Tensor([init_beta]))

    def forward(self, sdf):
        beta = self.min_beta + torch.abs(self.beta)

        alpha = 1 / beta
        # https://github.com/lioryariv/volsdf/blob/main/code/model/density.py
        return alpha * (0.5 + 0.5 * sdf.sign() * torch.expm1(-sdf.abs() / beta))

class SDFMLP(nn.Module):
    def __init__(self, input_dim=4, x_multires=-1, layer_dim=32, layers_num=2):
        super().__init__()
        self.x_embedding_fn = None
        if x_multires>0:
            self.x_embedding_fn = self.create_embedding_fn(x_multires)
            input_dim += 6 * x_multires

        output_dim = 1

        layers = []
        for i in range(layers_num):
            if i == 0:
                layers.append(nn.Linear(input_dim, layer_dim))
            elif i == layers_num - 1:
                layers.append(nn.Linear(layer_dim, output_dim))
            else:
                layers.append(nn.Linear(layer_dim, layer_dim))
            
            if i < layers_num - 1:  # No activation after the last layer
                layers.append(nn.ReLU())
        
        self.mlp = nn.Sequential(*layers)
        
        # 对每一层的权重进行高斯初始化并进行归一化
        for module in self.mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.1)
                nn.init.constant_(module.bias, 0.0)
    
    def create_embedding_fn(self, multires):
        embed_fns = []
        embed_fns.append(lambda x: x)

        max_freq = multires-1
        N_freqs = multires
        freq_bands = 2. ** torch.linspace(0., max_freq, N_freqs)

        for freq in freq_bands:
            for p_fn in [torch.sin, torch.cos]:
                embed_fns.append(lambda x, p_fn=p_fn,
                                        freq=freq: p_fn(x * freq))
        
        return embed_fns

    def forward(self, x, sdf_coarse, feature=None):
        if self.x_embedding_fn is not None:
            x_embedding = torch.cat([fn(x) for fn in self.x_embedding_fn], -1)
        else:
            x_embedding = x
        
        if feature is not None:
            input = torch.cat([x_embedding, sdf_coarse, feature], dim=1)
        else:
            input = torch.cat([x_embedding, sdf_coarse], dim=1)
        sdf_fine = self.mlp(input)
        return sdf_fine

class PlainVoxels(nn.Module):
    def __init__(self, 
                 voxel_size, 
                 num_grids, 
                 device, 
                 near=0.3, 
                 far=5, 
                 max_samples_per_ray=64,
                 embedding_dim=5,
                 x_multires=2):
        super().__init__()
        print(f"voxel_size={voxel_size}")
        print(f"num_grids={num_grids}")
        self.grid = UnBoundedSparseDenseGrid(
            in_dim=3,
            num_embeddings=num_grids,
            embedding_dim=embedding_dim,
            grid_dim=8,
            cell_size=voxel_size,
            device=device,
        )

        self.sdf_to_sigma = SDFToDensity(
            min_beta=voxel_size, init_beta=voxel_size * 2
        ).to(device)

        self.near = near
        self.far = far
        self.max_samples_per_ray = max_samples_per_ray

        input_dim = 3+1+(embedding_dim-5) # x, sdf, (feature)
        self.sdfmlp = SDFMLP(input_dim=input_dim, x_multires=x_multires).to(device)

    def parameters(self):
        return [
            {"params": self.grid.parameters()},
            {"params": self.sdfmlp.parameters()},
            {"params": self.sdf_to_sigma.parameters(), "lr": 1e-4},
        ]

    def fuse_dataset(self, dataset, dilation, exps=None):
        fuser = TSDFFusion(self.grid, dilation=dilation)
        fuser.fuse_dataset(dataset)

        mesh = self.marching_cubes()
        if exps is not None:
            o3d.io.write_triangle_mesh(f"{exps}/mesh.ply", mesh.to_legacy())

        # min_bound, max_bound, _ = get_aabb(mesh.to_legacy(), scale=1.2)
        gt_mesh = o3d.io.read_triangle_mesh(dataset.path / "../gt.ply")
        min_bound, max_bound, _ = get_aabb(gt_mesh, scale=1.2)
        fuser.prune_by_mesh_connected_components_(cluster_to_keep=10, min_bound=min_bound, max_bound=max_bound)
        fuser.prune_by_weight_()

        print(f"hash map size after pruning: {self.grid.engine.size()}")

    def forward(self, rays_o, rays_d, rays_d_norm, jitter=None):
        (rays_near, rays_far) = self.grid.ray_find_near_far(
            rays_o=rays_o,
            rays_d=rays_d,
            t_min=self.near,
            t_max=self.far,
            t_step=0.01,  # no use
        )
        # 在射线上均匀采样，并只保留落在稀疏-稠密体素网格有效区域内的点
        (ray_indices, t_nears, t_fars, prefix_sum_ray_samples,) = self.grid.ray_sample(
            rays_o=rays_o,
            rays_d=rays_d,
            rays_near=rays_near,
            rays_far=rays_far,
            max_samples_per_ray=self.max_samples_per_ray,
        )
        if jitter is not None:
            t_nears += jitter[..., 0:1]
            t_fars += jitter[..., 1:2]

        t_nears = t_nears.view(-1, 1)
        t_fars = t_fars.view(-1, 1)
        t_mid = 0.5 * (t_nears + t_fars)
        x = rays_o[ray_indices] + t_mid * rays_d[ray_indices]

        x.requires_grad_(True)
        embeddings, masks = self.grid(x, interpolation="linear")

        sdfs_ash = embeddings[..., 0:1].contiguous().view(-1, 1)
        rgbs = embeddings[..., 1:4].contiguous().view(-1, 3)
        ws = embeddings[..., 4:5].contiguous().view(-1,1)

        masks = masks.view(-1, 1)
        masks = masks * (ws.detach()!=0) #! 存在有些cell中的rgb没有初始化的case

        # MLP
        if embeddings.shape[-1]>5:
            features = embeddings[..., 5:].contiguous().view(-1, embeddings.shape[-1]-5)
        else:
            features = None
        sdfs = self.sdfmlp(x, sdfs_ash, features)

        sdf_grads = torch.autograd.grad(
            outputs=sdfs,
            inputs=x,
            grad_outputs=torch.ones_like(sdfs, requires_grad=False),
            create_graph=True,
        )[0]

        normals = F.normalize(sdf_grads, dim=-1)
        # print(f'normals.shape={normals.shape}, {normals}')
        sigmas = self.sdf_to_sigma(sdfs) * masks.float()

        weights = nerfacc.render_weight_from_density(
            t_starts=t_nears,
            t_ends=t_fars,
            sigmas=sigmas,
            ray_indices=ray_indices,
            n_rays=len(rays_o),
        )

        # TODO: could use concatenated rendering in one pass and dispatch
        # TODO: also can reuse the packed info
        rendered_rgb = nerfacc.accumulate_along_rays(
            weights=weights,
            ray_indices=ray_indices,
            values=rgbs,
            n_rays=len(rays_o),
        )

        rendered_depth = nerfacc.accumulate_along_rays(
            weights=weights,
            ray_indices=ray_indices,
            values=t_mid,
            n_rays=len(rays_o),
        )
        rays_near = rays_near.view(-1, 1) / rays_d_norm
        rays_far = rays_far.view(-1, 1) / rays_d_norm
        rendered_depth = rendered_depth / rays_d_norm

        rendered_normals = nerfacc.accumulate_along_rays(
            weights=weights,
            ray_indices=ray_indices,
            values=normals,
            n_rays=len(rays_o),
        )

        accumulated_weights = nerfacc.accumulate_along_rays(
            weights=weights,
            ray_indices=ray_indices,
            values=None,
            n_rays=len(rays_o),
        )
        # print(f'rendered_normals.shape={rendered_normals.shape}: {rendered_normals}')

        return {
            "rgb": rendered_rgb,
            "depth": rendered_depth,
            "normal": rendered_normals,
            "weights": accumulated_weights,
            "sdf_grads": sdf_grads,
            "near": rays_near,
            "far": rays_far,
        }

    def marching_cubes(self):
        sdf = self.grid.embeddings[..., 0].contiguous()
        weight = self.grid.embeddings[..., 4].contiguous()
        mesh = self.grid.marching_cubes(
            sdf,
            weight,
            vertices_only=False,
            color_fn=self.color_fn,
            normal_fn=None,
            iso_value=0.0,
            weight_thr=1,
        )
        return mesh
    
    def marching_cubes_mlp(self):
        # rewrite sdf using mlp
        grid_coords, cell_coords, grid_indices, cell_indices = self.grid.items()
        embeddings = self.grid.embeddings.clone()
        
        # 求通过grid_indices和cell_indices求出对应的x，并且按batch进行求解sdf_updated
        x = self.grid.cell_to_world(grid_coords, cell_coords) 
        x_batches = x.split(65536) # 分批处理以避免内存溢出

        sdf_updated_list = []
        with torch.no_grad():  # 确保在 marching_cubes 时不计算梯度
            for x_batch in x_batches:
                embeddings_batch, masks_batch = self.grid(x_batch, interpolation="linear")
                sdfs_ash = embeddings_batch[..., 0:1].contiguous().view(-1, 1)
                if embeddings_batch.shape[-1]>5:
                    features = embeddings_batch[..., 5:].contiguous().view(-1, embeddings_batch.shape[-1]-5)
                else:
                    features = None
                sdf_updated = self.sdfmlp(x_batch, sdfs_ash, features)
                sdf_updated_list.append(sdf_updated)

            sdf_updated_all = torch.cat(sdf_updated_list, dim=0)
            
            # 使用 .data 来避免梯度追踪
            embeddings[grid_indices, cell_indices, 0:1].data = sdf_updated_all.view_as(embeddings[grid_indices, cell_indices, 0:1]).data

        sdf = embeddings[..., 0].contiguous()
        weight = embeddings[..., 4].contiguous()
        mesh = self.grid.marching_cubes(
            sdf,
            weight,
            vertices_only=False,
            color_fn=self.color_fn,
            normal_fn=None,
            iso_value=0.0,
            weight_thr=1,
        )
        return mesh

    def occupancy_lineset(self, color=[0, 0, 1], scale=1.0):
        xyz000, _, _, _ = self.grid.items()
        xyz000 = xyz000.view(-1, 3)

        block_len = self.grid.cell_size * self.grid.grid_dim

        xyz000 = xyz000.cpu().numpy() * block_len
        xyz001 = xyz000 + np.array([[block_len * scale, 0, 0]])
        xyz010 = xyz000 + np.array([[0, block_len * scale, 0]])
        xyz100 = xyz000 + np.array([[0, 0, block_len * scale]])
        xyz = np.concatenate((xyz000, xyz001, xyz010, xyz100), axis=0).astype(
            np.float32
        )

        lineset = o3d.t.geometry.LineSet()
        lineset.point["positions"] = o3d.core.Tensor(xyz)

        n = len(xyz000)
        lineset000 = np.arange(0, n)
        lineset001 = np.arange(n, 2 * n)
        lineset010 = np.arange(2 * n, 3 * n)
        lineset100 = np.arange(3 * n, 4 * n)

        indices001 = np.stack((lineset000, lineset001), axis=1)
        indices010 = np.stack((lineset000, lineset010), axis=1)
        indices100 = np.stack((lineset000, lineset100), axis=1)
        indices = np.concatenate((indices001, indices010, indices100), axis=0)

        lineset.line["indices"] = o3d.core.Tensor(indices.astype(np.int32))
        colors = np.tile(color, (3 * n, 1))
        lineset.line["colors"] = o3d.core.Tensor(colors.astype(np.float32))
        return lineset

    def color_fn(self, x):
        embeddings, masks = self.grid(x, interpolation="linear")
        return embeddings[..., 1:4].contiguous()

    def weight_fn(self, x):
        embeddings, masks = self.grid(x, interpolation="linear")
        return embeddings[..., 4:5].contiguous()

    def grad_fn(self, x):
        x.requires_grad_(True)
        embeddings, masks = self.grid(x, interpolation="linear")

        grad_x = torch.autograd.grad(
            outputs=embeddings[..., 0],
            inputs=x,
            grad_outputs=torch.ones_like(embeddings[..., 0], requires_grad=False),
            create_graph=True,
        )[0]
        return grad_x * masks.float().view(-1, 1)

    def normal_fn(self, x):
        return F.normalize(self.grad_fn(x), dim=-1).contiguous()


if __name__ == "__main__":
    import argparse

    # fmt: off
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, required=True)
    parser.add_argument("--exps", type=str, default="debug")
    parser.add_argument("--num_grids", type=int, default=80000, help="capacity of sparse grids")
    parser.add_argument("--voxel_size", type=float, default=0.015)
    parser.add_argument("--feature_dim", type=int, default=-1, help="feature dimensions of ash")
    parser.add_argument("--x_multires", type=int, default=-1, help="feature dimensions of ash")
    parser.add_argument("--depth_type", type=str, default="sensor", choices=["sensor", "learned"])
    parser.add_argument("--depth_max", type=float, default=5.0, help="max depth value to truncate in meters")
    parser.add_argument("--ray_near", type=float, default=0.1, help="t_min of ray sampling")
    parser.add_argument("--ray_far", type=float, default=5.0, help="t_max of ray sampling")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=65536)
    args = parser.parse_args()
    # fmt: on

    import datetime

    scene = args.path.split("/")[-2]
    exps = f"logs/{scene}/" + args.exps
    writer = SummaryWriter(exps)

    # Load data
    dataset = ImageDataset(
        args.path,
        depth_type=args.depth_type,
        depth_max=args.depth_max,
        normalize_scene=False,
        generate_rays=True,
    )
    
    embedding_dim = 5
    if args.feature_dim>0:
        embedding_dim += args.feature_dim
    model = PlainVoxels(voxel_size=args.voxel_size, 
                        num_grids=args.num_grids, 
                        device=torch.device("cuda:0"), 
                        near=args.ray_near, 
                        far=args.ray_far,
                        max_samples_per_ray=64,
                        embedding_dim=embedding_dim,
                        x_multires=args.x_multires)
    dilation = 1 if args.depth_type == "sensor" else 2
    model.fuse_dataset(dataset, dilation, exps=f"logs/{scene}/")
    model.grid.gaussian_filter_(1, 1)
    mesh = model.marching_cubes()

    bbox_min, bbox_max = model.grid.get_bbox()
    bbox_lineset = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(
        o3d.geometry.AxisAlignedBoundingBox(
            min_bound=bbox_min.cpu().numpy(), max_bound=bbox_max.cpu().numpy()
        )
    )
    o3d.io.write_line_set(f"logs/{scene}/bbox_pruned.ply", bbox_lineset)
    o3d.io.write_triangle_mesh(f"logs/{scene}/mesh_pruned.ply", mesh.to_legacy())
    o3d.io.write_line_set(f"logs/{scene}/occ_lineset_pruned.ply", model.occupancy_lineset().to_legacy())

    batch_size = args.batch_size
    pixel_count = dataset.H * dataset.W
    train_dataloader = Dataloader(
        dataset, batch_size=batch_size, shuffle=True, device=torch.device("cuda:0")
    )

    optim = torch.optim.RMSprop(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optim, 0.9)

    # Training
    depth_loss_fn = ScaleAndShiftInvariantLoss()
    pbar = tqdm(range(args.steps + 1))

    jitter = None

    def reset_jitter_():
        jitter = (
            (torch.rand(batch_size, 2, device=torch.device("cuda:0")) * 2 - 1)
            * 0.5
            * args.voxel_size
        )

    for step in pbar:
        optim.zero_grad()
        datum = next(iter(train_dataloader))
        rays_o = datum["rays_o"]
        rays_d = datum["rays_d"]
        ray_norms = datum["rays_d_norm"]
        result = model(rays_o, rays_d, ray_norms, near=0.3, far=5.0, jitter=jitter)
        valid_mask = (result['weights'].detach()>0.5).squeeze().bool() # 避免无效采样点的情况

        rgb_gt = datum["rgb"]
        normal_gt = datum["normal"]
        depth_gt = datum["depth"]

        rgb_loss = F.mse_loss(result["rgb"][valid_mask], rgb_gt[valid_mask])

        normal_mask = (torch.sum(normal_gt, dim=-1) != 0).bool() & valid_mask
        normal_loss_l1 = F.l1_loss(
            result["normal"][normal_mask.bool()], 
            normal_gt[normal_mask.bool()]
        )
        normal_loss_cos = (1 - (result["normal"] * normal_gt).sum(dim=-1))[normal_mask.bool()].mean()

        if args.depth_type == "learned":
            depth_loss = depth_loss_fn(
                result["depth"].view(-1, 32, 32),
                depth_gt.view(-1, 32, 32),
                torch.ones_like(depth_gt.view(-1, 32, 32)).bool(),
            )
        elif args.depth_type == "sensor":
            depth_mask = (depth_gt > args.ray_near ) & (depth_gt < args.ray_far ) #避免无效的
            depth_mask = depth_mask.squeeze().bool() & valid_mask

            depth_loss = F.l1_loss(
                result["depth"][depth_mask], 
                (depth_gt * datum["depth_scale"])[depth_mask]
            )

        eikonal_loss_ray = (torch.norm(result["sdf_grads"], dim=-1) - 1).abs().mean()

        uniform_samples = model.grid.uniform_sample(batch_size)
        uniform_sdf_grads = model.grad_fn(uniform_samples)
        eikonal_loss_uniform = (torch.norm(uniform_sdf_grads, dim=-1) - 1).abs().mean()

        loss = (
            rgb_loss
            + 0.1 * normal_loss_l1
            + 0.1 * normal_loss_cos
            + 0.5 * depth_loss
            + 0.1 * eikonal_loss_ray
            + 0.1 * eikonal_loss_uniform
        )

        loss.backward()
        pbar.set_description(
            f"loss: {loss.item():.4f},"
            f"rgb: {rgb_loss.item():.4f},"
            f"normal_l1: {normal_loss_l1.item():.4f},"
            f"normal_cos: {normal_loss_cos.item():.4f},"
            f"depth: {depth_loss.item():.4f},"
            f"eikonal_ray: {eikonal_loss_ray.item():.4f}",
            f"eikonal_uniform: {eikonal_loss_uniform.item():.4f}",
        )
        optim.step()
        writer.add_scalar("loss/total", loss.item(), step)
        writer.add_scalar("loss/rgb", rgb_loss.item(), step)
        writer.add_scalar("loss/normal_l1", normal_loss_l1.item(), step)
        writer.add_scalar("loss/normal_cos", normal_loss_cos.item(), step)
        writer.add_scalar("loss/depth", depth_loss.item(), step)
        writer.add_scalar("loss/eikonal_ray", eikonal_loss_ray.item(), step)
        writer.add_scalar("loss/eikonal_uniform", eikonal_loss_uniform.item(), step)

        if step % 500 == 0:
            if step > 0:
                scheduler.step()
                reset_jitter_()

            mesh = model.marching_cubes_mlp()
            if mesh is not None:
                o3d.io.write_triangle_mesh(f"{exps}/mesh_{step}.ply", mesh.to_legacy())
            
            im_rgbs, im_weights, im_depths, \
                im_normals, im_near, im_far = render_info(model, dataset, 0, batch_size=batch_size)

            input_info = dataset.get_image(0)
            gt_rgbs, gt_depths, gt_normals = input_info["rgb"], input_info["depth"], (input_info["normal"]+1.0) / 2

            lis_imgs_cat1 = write_image_lis('_', 
                                            [im_rgbs, im_depths*50, im_normals, im_near*50],
                                            write_imgs=False)
            lis_imgs_cat2 = write_image_lis('_', 
                                            [gt_rgbs, gt_depths*50, gt_normals, im_far*50],
                                            write_imgs=False)
            lis_imgs_cat = write_image_lis('_', 
                                            [lis_imgs_cat1, lis_imgs_cat2],
                                            cat_mode='vertical', 
                                            write_imgs=False)
            writer.add_image("eval", np.transpose(lis_imgs_cat, (2, 0, 1))/255, step)

    os.system(f"python demo/eval_mesh.py --path {args.path} --exps {exps}")

    os.makedirs(f"{exps}/renders", exist_ok=True)
    for idx in tqdm(range(dataset.num_images), desc='Rendering image'):
        im_rgbs, im_weights, im_depths, \
                im_normals, im_near, im_far = render_info(model, dataset, idx, batch_size=batch_size)

        input_info = dataset.get_image(idx)
        gt_rgbs, gt_depths, gt_normals = input_info["rgb"], input_info["depth"], (input_info["normal"]+1.0) / 2

        lis_imgs_cat1 = write_image_lis('_', 
                                        [im_rgbs.clip(0, 1.0), im_depths*50, im_normals, im_near*50],
                                        write_imgs=False)
        lis_imgs_cat2 = write_image_lis('_', 
                                        [gt_rgbs, gt_depths*50, gt_normals, im_far*50],
                                        write_imgs=False)
        lis_imgs_cat = write_image_lis(f"{exps}/renders/{idx}.png", 
                                        [lis_imgs_cat1, lis_imgs_cat2],
                                        color_space = 'RGB',
                                        cat_mode='vertical', 
                                        write_imgs=True)

