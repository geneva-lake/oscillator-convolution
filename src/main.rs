mod args;
mod features;
mod phase;

use anyhow::Result;
use burn_wgpu::{Wgpu, WgpuDevice};
use burn::tensor::{Tensor, TensorData};
use clap::Parser;

use crate::args::Args;
use crate::features::{
    compute_feature_map_scales, match_max_score_with_pos, normalize_for_match,
};
use crate::phase::load_phase_image;

const DEFAULT_SCALES: &[f32] = &[1.0, 0.5, 0.25];
const DEFAULT_WINDOW: usize = 41;
const DEFAULT_STD_MULT: f32 = 2.0;

fn main() -> Result<()> {
    // Entry point: load phases, compute features, print recognition and interference metrics.
    let args = Args::parse();

    let (phase_img, (h, w)) = load_phase_image(&args.image)?;
    let (phase_tpl, (th, tw)) = load_phase_image(&args.template)?;

    let device = WgpuDevice::default();
    let phase_img_t = Tensor::<Wgpu, 2>::from_data(TensorData::new(phase_img, [h, w]), &device);
    let phase_tpl_t = Tensor::<Wgpu, 2>::from_data(TensorData::new(phase_tpl, [th, tw]), &device);

    // Filters are built from the template features and matched by sliding over the image features.
    let tpl_feat = compute_feature_map_scales(&phase_tpl_t, DEFAULT_SCALES, DEFAULT_WINDOW)?;
    let img_feat = compute_feature_map_scales(&phase_img_t, DEFAULT_SCALES, DEFAULT_WINDOW)?;
    let tpl_feat = normalize_for_match(tpl_feat)?;
    let img_feat = normalize_for_match(img_feat)?;
    let (score, x, y, mean, std) = match_max_score_with_pos(img_feat, tpl_feat)?;
    let threshold = mean + DEFAULT_STD_MULT * std;
    let recognized = score >= threshold;

    println!(
        "Recognition: {} (score={:.4}, threshold={:.4}, max_pos=({}, {}))",
        if recognized { "cat detected" } else { "not detected" },
        score,
        threshold,
        x,
        y
    );

    Ok(())
}
