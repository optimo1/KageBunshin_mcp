// preprocess.rs — Image loading, canvas normalization, Bilateral filtering, Otsu thresholding
//
// This module handles the entire image preprocessing pipeline:
//   1. Load image from disk
//   2. Downscale to 1080p max width while preserving aspect ratio
//   3. Apply Bilateral Filter to smooth noise while preserving edges
//   4. Apply Otsu's Adaptive Thresholding to produce a clean 1-bit layout
//
// All output is via the `tracing` crate to stderr — never println! to stdout.

use std::path::Path;
use tracing::{debug, info};

/// Represents a fully preprocessed image ready for contour extraction.
#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    /// Original image dimensions (before downscaling)
    pub original_width: u32,
    pub original_height: u32,
    /// Dimensions after downscaling
    pub processed_width: u32,
    pub processed_height: u32,
    /// Raw pixel buffer (grayscale, 8-bit, processed)
    pub pixels: Vec<u8>,
    /// Raw RGBA pixel buffer from original (for color profiling)
    pub rgba_pixels: Vec<u8>,
    /// Path to the source image
    pub source_path: String,
    /// Scale factor applied
    pub scale_factor: f64,
}

/// Maximum target width for canvas normalization (1080p standard).
const MAX_TARGET_WIDTH: u32 = 1920;

/// Maximum target height for canvas normalization.
const MAX_TARGET_HEIGHT: u32 = 1080;

impl PreprocessedImage {
    /// Load an image from disk and run the full preprocessing pipeline.
    pub fn from_path(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        info!("Loading image: {}", path.display());

        // Load the image using the `image` crate
        let img = image::open(path)
            .map_err(|e| format!("Failed to open image file {}: {}", path.display(), e))?;

        let original_width = img.width();
        let original_height = img.height();
        info!(
            "Image loaded: {}x{} ({} px)",
            original_width,
            original_height,
            original_width * original_height
        );

        // Step 1: Downscale if necessary
        let (scaled_width, scaled_height, scale_factor) = compute_downscale(
            original_width,
            original_height,
            MAX_TARGET_WIDTH,
            MAX_TARGET_HEIGHT,
        );

        let scaled_img = if scale_factor < 1.0 {
            debug!(
                "Downscaling by factor {:.4}: {}x{} -> {}x{}",
                scale_factor,
                original_width,
                original_height,
                scaled_width,
                scaled_height,
            );
            img.resize_exact(
                scaled_width,
                scaled_height,
                image::imageops::FilterType::Lanczos3,
            )
        } else {
            debug!("Image within target dimensions — no downscaling needed");
            img
        };

        // Convert to grayscale (single-channel 8-bit) for OpenCV processing
        let gray_pixels = scaled_img.to_luma8().into_raw();

        // Keep RGBA for color profiling
        let rgba_pixels = scaled_img.to_rgba8().into_raw();

        // Step 2 & 3: Apply Bilateral Filter then Otsu Threshold via OpenCV
        let processed_pixels = apply_bilateral_and_otsu(&gray_pixels, scaled_width, scaled_height)?;

        info!(
            "Preprocessing complete: {}x{} (scale={:.4})",
            scaled_width,
            scaled_height,
            scale_factor,
        );

        Ok(PreprocessedImage {
            original_width,
            original_height,
            processed_width: scaled_width,
            processed_height: scaled_height,
            pixels: processed_pixels,
            rgba_pixels,
            source_path: path.to_string_lossy().to_string(),
            scale_factor,
        })
    }

    /// Get pixel value at (x, y) in the processed binary image.
    /// Returns `true` for white (edge/foreground), `false` for black (background).
    pub fn pixel_at(&self, x: u32, y: u32) -> bool {
        if x >= self.processed_width || y >= self.processed_height {
            return false;
        }
        let idx = (y * self.processed_width + x) as usize;
        self.pixels[idx] > 128
    }

    /// Get RGBA pixel at (x, y) from the color image.
    pub fn rgba_at(&self, x: u32, y: u32) -> Option<(u8, u8, u8, u8)> {
        if x >= self.processed_width || y >= self.processed_height {
            return None;
        }
        let idx = (y * self.processed_width + x) as usize * 4;
        Some((
            self.rgba_pixels[idx],
            self.rgba_pixels[idx + 1],
            self.rgba_pixels[idx + 2],
            self.rgba_pixels[idx + 3],
        ))
    }
}

/// Compute the downscale dimensions while maintaining aspect ratio.
fn compute_downscale(orig_w: u32, orig_h: u32, max_w: u32, max_h: u32) -> (u32, u32, f64) {
    let mut scale = 1.0_f64;

    if orig_w > max_w {
        scale = max_w as f64 / orig_w as f64;
    }
    if orig_h > max_h {
        let h_scale = max_h as f64 / orig_h as f64;
        if h_scale < scale {
            scale = h_scale;
        }
    }

    let new_w = (orig_w as f64 * scale).round() as u32;
    let new_h = (orig_h as f64 * scale).round() as u32;

    (new_w.max(1), new_h.max(1), scale)
}

/// Apply OpenCV Bilateral Filter followed by Otsu's Adaptive Thresholding.
///
/// The bilateral filter smooths out compression artifacts and anti-aliasing
/// while preserving sharp edges. Otsu's method then computes an optimal
/// threshold to produce a clean 1-bit edge map.
fn apply_bilateral_and_otsu(
    gray_pixels: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    use opencv::core::Mat;
    use opencv::imgproc;
    use opencv::prelude::*;

    let _width_i = width as i32;
    let height_i = height as i32;

    // Create OpenCV Mat from the grayscale pixel buffer
    // Mat::from_slice creates a 1-row Mat
    let src_flat = Mat::from_slice(gray_pixels)?;
    let src = src_flat.reshape(1, height_i)?;

    // Step 2: Apply Bilateral Filter
    // Parameters: d=9 (diameter), sigma_color=75, sigma_space=75
    // These values provide good edge-preserving smoothing for UI screenshots
    let mut bilateral_mat = Mat::default();
    imgproc::bilateral_filter(
        &src,
        &mut bilateral_mat,
        9,    // d: diameter of pixel neighborhood
        75.0, // sigma_color: filter sigma in color space
        75.0, // sigma_space: filter sigma in coordinate space
        opencv::core::BORDER_DEFAULT,
    )?;

    // Step 3: Apply Otsu's Adaptive Thresholding
    let mut otsu_mat = Mat::default();
    imgproc::threshold(
        &bilateral_mat,
        &mut otsu_mat,
        0.0,   // threshold (ignored for Otsu)
        255.0, // max value
        imgproc::THRESH_BINARY | imgproc::THRESH_OTSU,
    )?;

    // Extract pixel data back to Vec<u8>
    let bytes = otsu_mat.data_bytes()?;
    let result = bytes.to_vec();

    debug!(
        "Bilateral + Otsu applied: {}x{} -> {} binary pixels",
        width,
        height,
        result.len(),
    );

    Ok(result)
}

/// Convenience function: preprocess and return the binary edge image as 2D grid.
/// Useful for diagnostic output to stderr (visual validation pattern).
pub fn preprocess_to_edge_map(path: &Path) -> Result<Vec<Vec<bool>>, Box<dyn std::error::Error>> {
    let preprocessed = PreprocessedImage::from_path(path)?;
    let mut grid = Vec::with_capacity(preprocessed.processed_height as usize);

    for y in 0..preprocessed.processed_height {
        let mut row = Vec::with_capacity(preprocessed.processed_width as usize);
        for x in 0..preprocessed.processed_width {
            row.push(preprocessed.pixel_at(x, y));
        }
        grid.push(row);
    }

    Ok(grid)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_compute_downscale_within_bounds() {
        let (w, h, scale) = compute_downscale(1024, 768, 1920, 1080);
        assert_eq!(w, 1024);
        assert_eq!(h, 768);
        assert!((scale - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_compute_downscale_oversized() {
        let (w, h, scale) = compute_downscale(3840, 2160, 1920, 1080);
        assert_eq!(w, 1920);
        assert_eq!(h, 1080);
        assert!((scale - 0.5).abs() < 0.01);
    }

    #[test]
    fn test_compute_downscale_aspect_ratio_preserved() {
        let (w, h, _scale) = compute_downscale(3840, 2160, 1920, 1080);
        // 3840/2160 = 1920/1080 = 16/9
        assert!((w as f64 / h as f64 - 16.0 / 9.0).abs() < 0.01);
    }

    #[test]
    fn test_compute_downscale_width_only() {
        let (w, h, scale) = compute_downscale(4000, 1000, 1920, 1080);
        // Width is the constraint
        assert!(w <= 1920);
        assert!(h <= 1000);
        assert!(h > 0);
        assert!(scale < 1.0);
        // Check aspect ratio preserved
        assert!((w as f64 / h as f64 - 4.0).abs() < 0.1);
    }

    #[test]
    fn test_compute_downscale_height_only() {
        let (w, h, scale) = compute_downscale(500, 2000, 1920, 1080);
        // Height is the constraint
        assert_eq!(h, 1080);
        assert!(w > 0);
        assert!(scale < 1.0);
    }

    #[test]
    fn test_compute_downscale_minimum() {
        let (w, h, _scale) = compute_downscale(1, 1, 1920, 1080);
        assert!(w >= 1);
        assert!(h >= 1);
    }

    #[test]
    fn test_preprocessed_image_nonexistent_file() {
        let result = PreprocessedImage::from_path(Path::new("/nonexistent/test.png"));
        assert!(result.is_err());
    }

    #[test]
    fn test_preprocessed_image_creation() {
        // Create a small synthetic PNG image
        let dir = std::env::temp_dir().join(format!("kage_preprocess_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let path = dir.join("test_small.png");
        let img = image::RgbaImage::from_fn(100, 80, |x, y| {
            // Create a simple pattern: white rectangle on black background
            if x > 20 && x < 80 && y > 10 && y < 70 {
                image::Rgba([255, 255, 255, 255])
            } else {
                image::Rgba([0, 0, 0, 255])
            }
        });
        img.save(&path).unwrap();

        let preprocessed = PreprocessedImage::from_path(&path).unwrap();
        assert_eq!(preprocessed.original_width, 100);
        assert_eq!(preprocessed.original_height, 80);
        assert_eq!(preprocessed.processed_width, 100); // Within bounds
        assert_eq!(preprocessed.processed_height, 80);
        assert!(!preprocessed.pixels.is_empty());

        // Clean up
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_pixel_at_bounds() {
        let dir = std::env::temp_dir().join(format!("kage_pixel_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let path = dir.join("test.png");
        let img = image::RgbaImage::new(50, 50);
        img.save(&path).unwrap();

        let preprocessed = PreprocessedImage::from_path(&path).unwrap();
        assert!(!preprocessed.pixel_at(999, 999)); // Out of bounds -> false
        assert!(!preprocessed.pixel_at(0, 0)); // Black pixel

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_rgba_at_bounds() {
        let dir = std::env::temp_dir().join(format!("kage_rgba_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let path = dir.join("test.png");
        let img = image::RgbaImage::new(50, 50);
        img.save(&path).unwrap();

        let preprocessed = PreprocessedImage::from_path(&path).unwrap();
        assert!(preprocessed.rgba_at(999, 999).is_none());
        assert!(preprocessed.rgba_at(0, 0).is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_preprocess_to_edge_map() {
        let dir = std::env::temp_dir().join(format!("kage_edge_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let path = dir.join("test.png");
        let img = image::RgbaImage::new(64, 48);
        img.save(&path).unwrap();

        let grid = preprocess_to_edge_map(&path).unwrap();
        assert_eq!(grid.len(), 48);
        assert_eq!(grid[0].len(), 64);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
