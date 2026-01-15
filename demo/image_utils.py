import numpy as np
import torch
import cv2

# concatenate images
def write_image_lis(path_img_cat, lis_imgs, use_cmap = False, interval_img = 20, cat_mode = 'horizontal', color_space = 'BGR', write_imgs=True):
    '''Concatenate an image list to a single image and save it to the target path
    Args:
        cat_mode: horizonal/vertical
    '''
    img_cat = []
    for i in range(len(lis_imgs)):
        img = lis_imgs[i].squeeze()
        H, W = img.shape[:2]
        
        if use_cmap:
            img = convert_gray_to_cmap(img.squeeze()) if img.ndim==2 or img.shape[-1]==1 else img
        else:
            img = np.stack([img.squeeze()]*3, axis=-1) if img.ndim==2 or img.shape[-1]==1 else img

        if img.max() <= 1.0:
            img *= 255

        img_cat.append(img)
        if cat_mode == 'horizontal':
            img_cat.append(255 * np.ones((H, interval_img, 3)).astype('uint8'))
        elif cat_mode == 'vertical':
            img_cat.append(255 * np.ones((interval_img, W, 3)).astype('uint8'))
    
    if cat_mode == 'horizontal':
        img_cat = np.concatenate(img_cat[:-1], axis=1)
    elif cat_mode == 'vertical':
        img_cat = np.concatenate(img_cat[:-1], axis=0)
    else:
        raise NotImplementedError
    if color_space == 'RGB':
        img_cat = cv2.cvtColor(img_cat.astype(np.uint8), cv2.COLOR_BGR2RGB)
    
    if write_imgs:
        cv2.imwrite(path_img_cat, img_cat)

    return img_cat

def render_info(model, dataset, idx, batch_size=409):
    rays_batches = dataset.get_rays(idx)

    rays_o = torch.from_numpy(rays_batches["rays_o"]).split(batch_size)
    rays_d = torch.from_numpy(rays_batches["rays_d"]).split(batch_size)
    rays_norms = torch.from_numpy(rays_batches["rays_d_norm"]).split(batch_size)

    im_rgbs = []
    im_weights = []
    im_depths = []
    im_normals = []
    im_near = []
    im_far = []
    for rays_o_batch, rays_d_batch, rays_norms_batch in zip(rays_o, rays_d, rays_norms):
        result = model(rays_o_batch.to(torch.device("cuda:0")), 
                        rays_d_batch.to(torch.device("cuda:0")), 
                        rays_norms_batch.to(torch.device("cuda:0")))
        
        im_rgbs.append(result["rgb"].detach().cpu().numpy())
        im_weights.append(result["weights"].detach().cpu().numpy())
        im_depths.append(result["depth"].detach().cpu().numpy())
        im_normals.append(result["normal"].detach().cpu().numpy())
        im_near.append(result["near"].detach().cpu().numpy())
        im_far.append(result["far"].detach().cpu().numpy())

    im_rgbs = np.concatenate(im_rgbs, axis=0).reshape(dataset.H, dataset.W, 3)
    im_weights = np.concatenate(im_weights, axis=0).reshape(
        dataset.H, dataset.W, 1
    )
    im_depths = np.concatenate(im_depths, axis=0).reshape(
        dataset.H, dataset.W, 1
    )
    im_normals = (
        np.concatenate(im_normals, axis=0).reshape(dataset.H, dataset.W, 3)
        + 1.0
    ) * 0.5
    im_near = np.concatenate(im_near, axis=0).reshape(dataset.H, dataset.W, 1)
    im_far = np.concatenate(im_far, axis=0).reshape(dataset.H, dataset.W, 1)

    return im_rgbs, im_weights, im_depths, im_normals, im_near, im_far