use std::f32::consts::PI;
use std::path::PathBuf;

use anyhow::{Context, Result};
use image::ImageReader;

pub fn load_phase_image(path: &PathBuf) -> Result<(Vec<f32>, (usize, usize))> {
    // Load an image and convert grayscale intensity to phase in [0, 2π].
    let img = ImageReader::open(path)
        .with_context(|| format!("Failed to open image: {}", path.display()))?
        .decode()
        .with_context(|| format!("Failed to decode image: {}", path.display()))?
        .to_luma8();

    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut phase = Vec::with_capacity(w * h);

    for p in img.pixels() {
        let intensity = p[0] as f32 / 255.0;
        let phi = 2.0 * PI * intensity;
        phase.push(phi);
    }

    Ok((phase, (h, w)))
}
