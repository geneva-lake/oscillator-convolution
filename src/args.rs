use std::path::PathBuf;

use clap::Parser;

#[derive(Parser, Debug)]
#[command(author, version, about)]
pub struct Args {
    /// Path to input JPEG image
    #[arg(long, default_value = "walking-cat.jpeg")]
    pub image: PathBuf,

    /// Path to template (clean cat) image
    #[arg(long, default_value = "clean-cat.jpg")]
    pub template: PathBuf,
}
