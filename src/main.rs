use std::f32::consts::PI;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use burn::tensor::{Tensor, TensorData};
use burn_wgpu::{Wgpu, WgpuDevice};
use clap::Parser;
use image::ImageReader;

#[derive(Parser, Debug)]
#[command(author, version, about)]
struct Args {
    /// Path to input JPEG image
    #[arg(long, default_value = "walking-cat.jpeg")]
    image: PathBuf,

    /// Where to write interference magnitude map (PNG)
    #[arg(long, default_value = "interference.png")]
    map_out: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();

    let (phase, (h, w)) = load_phase_image(&args.image)?;
    save_filter_phase_map(&phase, h, w, &args.map_out)?;
    let device = WgpuDevice::default();
    run_interference_demo(&phase, h, w, device)?;

    Ok(())
}

fn load_phase_image(path: &PathBuf) -> Result<(Vec<f32>, (usize, usize))> {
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

fn run_interference_demo(phase: &[f32], h: usize, w: usize, device: WgpuDevice) -> Result<()> {
    type B = Wgpu<f32, i32, u32>;

    // Input complex field from phase: exp(i*phase)
    let (real_in, imag_in) = phase_to_complex::<B>(phase, h, w, &device);

    // Filter: inverse phase (conjugate)
    let (real_f, imag_f) = phase_to_conjugate::<B>(phase, h, w, &device);

    // Elementwise complex multiply then sum (interference)
    let re = real_in.clone().mul(real_f.clone()).sub(imag_in.clone().mul(imag_f.clone()));
    let im = real_in.mul(imag_f).add(imag_in.mul(real_f));

    let re_sum = re.sum();
    let im_sum = im.sum();

    let mag = re_sum.clone().mul(re_sum).add(im_sum.clone().mul(im_sum)).sqrt();
    let mag_val = scalar_f32(mag)?;

    println!("Interference magnitude: {mag_val}");
    Ok(())
}

fn phase_to_complex<B: burn::tensor::backend::Backend>(
    phase: &[f32],
    h: usize,
    w: usize,
    device: &B::Device,
) -> (Tensor<B, 2>, Tensor<B, 2>) {
    let mut real = Vec::with_capacity(phase.len());
    let mut imag = Vec::with_capacity(phase.len());

    for &p in phase {
        real.push(p.cos());
        imag.push(p.sin());
    }

    let real = Tensor::<B, 2>::from_data(TensorData::new(real, [h, w]), device);
    let imag = Tensor::<B, 2>::from_data(TensorData::new(imag, [h, w]), device);

    (real, imag)
}

fn phase_to_conjugate<B: burn::tensor::backend::Backend>(
    phase: &[f32],
    h: usize,
    w: usize,
    device: &B::Device,
) -> (Tensor<B, 2>, Tensor<B, 2>) {
    let mut real = Vec::with_capacity(phase.len());
    let mut imag = Vec::with_capacity(phase.len());

    for &p in phase {
        real.push(p.cos());
        imag.push(-p.sin());
    }

    let real = Tensor::<B, 2>::from_data(TensorData::new(real, [h, w]), device);
    let imag = Tensor::<B, 2>::from_data(TensorData::new(imag, [h, w]), device);

    (real, imag)
}

fn scalar_f32<B: burn::tensor::backend::Backend>(t: Tensor<B, 1>) -> Result<f32> {
    let data = t.to_data();
    let slice = data
        .as_slice::<f32>()
        .context("Tensor not f32")?;
    slice
        .get(0)
        .copied()
        .ok_or_else(|| anyhow::anyhow!("Empty tensor"))
}

fn save_filter_phase_map(phase: &[f32], h: usize, w: usize, path: &PathBuf) -> Result<()> {
    if phase.len() != h * w {
        bail!("Unexpected phase size");
    }

    let mut buf = Vec::with_capacity(h * w);
    for &v in phase {
        // Filter phase is inverted: -v
        let pv = -v;
        // Phase is in [-pi, pi], map to [0, 1]
        let norm = (pv + PI) / (2.0 * PI);
        let px = (norm.clamp(0.0, 1.0) * 255.0).round() as u8;
        buf.push(px);
    }

    let img = image::GrayImage::from_raw(w as u32, h as u32, buf)
        .context("Failed to build interference image")?;
    img.save(path)
        .with_context(|| format!("Failed to save interference image: {}", path.display()))?;
    Ok(())
}
