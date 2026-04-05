use anyhow::{bail, Context, Result};
use burn::tensor::module::{avg_pool2d, conv2d, interpolate};
use burn::tensor::ops::{ConvOptions, InterpolateMode, InterpolateOptions};
use burn::tensor::{Tensor, TensorData};
use burn::tensor::backend::Backend;

pub fn compute_feature_map_scales<B: Backend>(
    phase: &Tensor<B, 2>,
    scales: &[f32],
    window: usize,
) -> Result<Tensor<B, 2>> {
    // Compute a multi-scale texture feature map from phase using gradient and local variance.
    if window < 3 || window % 2 == 0 {
        bail!("Window must be odd and >= 3");
    }
    let [h, w] = phase.dims();

    let mut out: Option<Tensor<B, 2>> = None;
    for &s in scales {
        let (x4, _sh, _sw) = resize_phase_tensor(phase, h, w, s)?;
        let (mean4, std4) = local_mean_std(x4.clone(), window);
        let ph_norm = x4.sub(mean4).div(std4.add_scalar(1e-6));
        let grad = grad_mag(ph_norm.clone());
        let var = local_variance(ph_norm, window);
        let grad_n = normalize_tensor(grad)?;
        let var_n = normalize_tensor(var)?;

        let score4 = grad_n.add(var_n).mul_scalar(0.5);
        let score4 = interpolate(
            score4,
            [h, w],
            InterpolateOptions::new(InterpolateMode::Bilinear),
        );
        let score2 = from_nchw(score4);

        out = Some(match out {
            Some(prev) => prev.max_pair(score2),
            None => score2,
        });
    }

    out.ok_or_else(|| anyhow::anyhow!("No valid scales"))
}

pub fn match_max_score_with_pos<B: Backend>(
    image_feat: Tensor<B, 2>,
    template_feat: Tensor<B, 2>,
) -> Result<(f32, usize, usize, f32, f32)> {
    // Compute max dot-product similarity by sliding template features over the image features.
    let [h, w] = image_feat.dims();
    let [th, tw] = template_feat.dims();
    if th > h || tw > w {
        bail!("Template features must be smaller than or equal to image features");
    }

    let input4 = to_nchw(image_feat);
    let weight4 = to_nchw(template_feat);
    let opts = ConvOptions::new([1, 1], [0, 0], [1, 1], 1);
    let out = conv2d(input4, weight4, None, opts).div_scalar((th * tw) as f32);
    let [_n, _c, oh, ow] = out.dims();

    let mean = scalar_f32(out.clone().mean())?;
    let mean2 = scalar_f32(out.clone().square().mean())?;
    let var = (mean2 - mean * mean).max(0.0);
    let std = var.sqrt().max(1e-6);

    let flat = out.reshape([oh * ow]);
    let (max_t, idx_t) = flat.max_dim_with_indices(0);
    let score = scalar_f32(max_t)?;
    let idx = scalar_i32(idx_t)? as usize;
    let y = idx / ow;
    let x = idx % ow;

    Ok((score, x, y, mean, std))
}

pub fn normalize_for_match<B: Backend>(map: Tensor<B, 2>) -> Result<Tensor<B, 2>> {
    // Normalize feature map to zero-mean, unit-std before matching.
    let mean = scalar_f32(map.clone().mean())?;
    let mean2 = scalar_f32(map.clone().square().mean())?;
    let var = (mean2 - mean * mean).max(0.0);
    let std = var.sqrt().max(1e-6);
    Ok(map.sub_scalar(mean).div_scalar(std))
}

fn resize_phase_tensor<B: Backend>(
    phase: &Tensor<B, 2>,
    h: usize,
    w: usize,
    scale: f32,
) -> Result<(Tensor<B, 4>, usize, usize)> {
    // Resize phase with tensor interpolation, keeping it on the GPU.
    let nh = ((h as f32) * scale).round().max(1.0) as usize;
    let nw = ((w as f32) * scale).round().max(1.0) as usize;
    let x4 = to_nchw(phase.clone());
    let x4 = interpolate(x4, [nh, nw], InterpolateOptions::new(InterpolateMode::Bilinear));
    Ok((x4, nh, nw))
}

fn to_nchw<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 4> {
    // Convert HxW tensor to NCHW (1,1,H,W).
    x.unsqueeze::<4>()
}

fn from_nchw<B: Backend>(x: Tensor<B, 4>) -> Tensor<B, 2> {
    // Convert NCHW tensor back to HxW.
    let x: Tensor<B, 3> = x.squeeze_dim(0);
    let x: Tensor<B, 2> = x.squeeze_dim(0);
    x
}

fn grad_mag<B: Backend>(x4: Tensor<B, 4>) -> Tensor<B, 4> {
    // Compute gradient magnitude using simple Sobel-like kernels.
    let device = x4.device();
    let kx = vec![
        -1.0f32, 0.0, 1.0,
        -2.0, 0.0, 2.0,
        -1.0, 0.0, 1.0,
    ];
    let ky = vec![
        -1.0f32, -2.0, -1.0,
         0.0,  0.0,  0.0,
         1.0,  2.0,  1.0,
    ];
    let wx = Tensor::<B, 4>::from_data(TensorData::new(kx, [1, 1, 3, 3]), &device);
    let wy = Tensor::<B, 4>::from_data(TensorData::new(ky, [1, 1, 3, 3]), &device);

    let opts = ConvOptions::new([1, 1], [1, 1], [1, 1], 1);
    let dx = conv2d(x4.clone(), wx, None, opts.clone());
    let dy = conv2d(x4, wy, None, opts);

    dx.square().add(dy.square()).sqrt()
}

fn local_mean_std<B: Backend>(x4: Tensor<B, 4>, window: usize) -> (Tensor<B, 4>, Tensor<B, 4>) {
    // Compute local mean/std using avg pooling.
    let r = window / 2;
    let mean = avg_pool2d(
        x4.clone(),
        [window, window],
        [1, 1],
        [r, r],
        false,
        false,
    );
    let mean2 = avg_pool2d(
        x4.square(),
        [window, window],
        [1, 1],
        [r, r],
        false,
        false,
    );
    let var = mean2.sub(mean.clone().square()).clamp_min(0.0);
    let std = var.sqrt();
    (mean, std)
}

fn local_variance<B: Backend>(x4: Tensor<B, 4>, window: usize) -> Tensor<B, 4> {
    // Compute local variance using avg pooling.
    let r = window / 2;
    let mean = avg_pool2d(
        x4.clone(),
        [window, window],
        [1, 1],
        [r, r],
        false,
        false,
    );
    let mean2 = avg_pool2d(
        x4.square(),
        [window, window],
        [1, 1],
        [r, r],
        false,
        false,
    );
    mean2.sub(mean.square()).clamp_min(0.0)
}

fn normalize_tensor<B: Backend>(x4: Tensor<B, 4>) -> Result<Tensor<B, 4>> {
    // Min-max normalize a tensor to [0,1].
    let min = scalar_f32(x4.clone().min())?;
    let max = scalar_f32(x4.clone().max())?;
    let denom = if (max - min).abs() < 1e-12 { 1.0 } else { max - min };
    Ok(x4.sub_scalar(min).div_scalar(denom))
}

fn scalar_f32<B: Backend>(t: Tensor<B, 1>) -> Result<f32> {
    let data = t.to_data();
    let slice = data.as_slice::<f32>().context("Tensor not f32")?;
    slice
        .get(0)
        .copied()
        .ok_or_else(|| anyhow::anyhow!("Empty tensor"))
}

fn scalar_i32<B: Backend>(t: Tensor<B, 1, burn::tensor::Int>) -> Result<i32> {
    let data = t.to_data();
    let slice = data.as_slice::<i32>().context("Tensor not i32")?;
    slice
        .get(0)
        .copied()
        .ok_or_else(|| anyhow::anyhow!("Empty tensor"))
}
