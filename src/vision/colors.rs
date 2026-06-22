// colors.rs — Inner-60% K-Means color clustering & directional gradient tracing
//
// For each extracted contour, this module:
//   1. Clips to the inner 60% bounding box (removes borders/shadows)
//   2. Runs K-Means clustering to find the dominant background color
//   3. If variance is high, runs directional gradient detection
//
// The `palette` crate is used for color space conversions.

use std::collections::HashMap;
use tracing::{debug, info, warn};

use super::kage::Contour;
use super::preprocess::PreprocessedImage;

/// Color profile for a single UI element.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ElementColorProfile {
    /// Contour ID this profile belongs to
    pub contour_id: usize,
    /// Dominant background color as hex string (e.g., "#1e293b")
    pub dominant_color: String,
    /// If a gradient was detected, a CSS gradient string (e.g., "linear-gradient(180deg, #1e293b, #0f172a)")
    pub gradient: Option<String>,
    /// Percentage of variance in the sampled region
    pub variance_pct: f64,
    /// Number of distinct color clusters found
    pub cluster_count: usize,
    /// Average luminance of the region (0.0 = black, 1.0 = white)
    pub luminance: f64,
}

/// A single pixel sample with RGB components.
#[derive(Debug, Clone, Copy)]
pub struct RgbSample {
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

/// Maximum number of K-Means iterations.
const MAX_KMEANS_ITERATIONS: usize = 20;

/// Minimum variance threshold to trigger gradient detection.
const GRADIENT_VARIANCE_THRESHOLD: f64 = 0.15;

/// Compute color profiles for all extracted contours in the hierarchy.
pub fn profile_elements(
    preprocessed: &PreprocessedImage,
    hierarchy: &super::kage::ContourHierarchy,
) -> Result<HashMap<usize, ElementColorProfile>, Box<dyn std::error::Error>> {
    info!(
        "Profiling colors for {} contours",
        hierarchy.contours.len()
    );

    let mut profiles = HashMap::new();

    for contour in &hierarchy.contours {
        let sample_count = (contour.width * contour.height) as usize;
        if sample_count < 4 {
            // Too small to profile meaningfully
            debug!("Skipping color profile for contour {}: too small ({}px)", contour.id, sample_count);
            continue;
        }

        // Sample the inner 60% bounding box region
        let samples = sample_inner_60_percent(preprocessed, contour);

        if samples.is_empty() {
            warn!("No color samples for contour {} — skipping", contour.id);
            continue;
        }

        // Run K-Means clustering
        let (dominant_color, clusters, variance) = kmeans_color_clustering(&samples, 3);

        // Compute average luminance
        let luminance = compute_avg_luminance(&samples);

        // Check for gradient patterns if variance is high enough
        let gradient = if variance > GRADIENT_VARIANCE_THRESHOLD {
            detect_gradient(preprocessed, contour)
        } else {
            None
        };

        let profile = ElementColorProfile {
            contour_id: contour.id,
            dominant_color: rgb_to_hex(dominant_color.r, dominant_color.g, dominant_color.b),
            gradient,
            variance_pct: variance * 100.0,
            cluster_count: clusters,
            luminance,
        };

        profiles.insert(contour.id, profile);
    }

    info!("Color profiling complete: {} elements profiled", profiles.len());
    Ok(profiles)
}

/// Sample pixels from the inner 60% bounding box of a contour.
///
/// This clips the outer 40% (20% per side) to avoid border artifacts,
/// stroke edges, and drop shadows.
fn sample_inner_60_percent(
    preprocessed: &PreprocessedImage,
    contour: &Contour,
) -> Vec<RgbSample> {
    let margin_x = (contour.width as f64 * 0.20).round() as i32;
    let margin_y = (contour.height as f64 * 0.20).round() as i32;

    let inner_x = (contour.x + margin_x).max(0);
    let inner_y = (contour.y + margin_y).max(0);
    let inner_w = (contour.width - 2 * margin_x).max(1) as u32;
    let inner_h = (contour.height - 2 * margin_y).max(1) as u32;

    let mut samples = Vec::with_capacity((inner_w * inner_h) as usize);

    // Sample every other pixel for performance on large regions (max 2000 samples)
    let step_x = (inner_w / 100).max(1);
    let step_y = (inner_h / 100).max(1);

    for y_offset in (0..inner_h).step_by(step_y as usize) {
        for x_offset in (0..inner_w).step_by(step_x as usize) {
            let px = inner_x as u32 + x_offset;
            let py = inner_y as u32 + y_offset;

            if let Some((r, g, b, _a)) = preprocessed.rgba_at(px, py) {
                samples.push(RgbSample { r, g, b });
            }
        }
    }

    // Fallback if step sampling yielded too few samples
    if samples.len() < 4 {
        samples.clear();
        for y_offset in 0..inner_h {
            for x_offset in 0..inner_w {
                let px = inner_x as u32 + x_offset;
                let py = inner_y as u32 + y_offset;
                if let Some((r, g, b, _a)) = preprocessed.rgba_at(px, py) {
                    samples.push(RgbSample { r, g, b });
                    if samples.len() >= 2000 {
                        break;
                    }
                }
            }
            if samples.len() >= 2000 {
                break;
            }
        }
    }

    debug!(
        "Sampled {} pixels from inner 60% of contour {} (region: {}x{})",
        samples.len(),
        contour.id,
        inner_w,
        inner_h,
    );

    samples
}

/// Run a simple K-Means clustering algorithm on RGB samples.
///
/// Returns (dominant_cluster_center, cluster_count, variance).
pub fn kmeans_color_clustering(samples: &[RgbSample], k: usize) -> (RgbSample, usize, f64) {
    if samples.is_empty() {
        return (RgbSample { r: 0, g: 0, b: 0 }, 1, 0.0);
    }

    if samples.len() < k {
        // Not enough samples — return average
        let avg = average_rgb(samples);
        return (avg, 1, 0.0);
    }

    let k = k.min(samples.len());

    // Initialize centroids using k-means++ style (simple: uniformly spaced indices)
    let step = samples.len() / k;
    let mut centroids: Vec<(f64, f64, f64)> = (0..k)
        .map(|i| {
            let s = &samples[(i * step).min(samples.len() - 1)];
            (s.r as f64, s.g as f64, s.b as f64)
        })
        .collect();

    // Track cluster assignments
    let mut assignments = vec![0usize; samples.len()];
    let mut cluster_sizes = vec![0usize; k];

    // Initial assignment (before loop so cluster_sizes is computed even on first iteration)
    for (i, sample) in samples.iter().enumerate() {
        let (sr, sg, sb) = (sample.r as f64, sample.g as f64, sample.b as f64);
        let mut min_dist = f64::MAX;
        let mut best_cluster = 0;
        for (c, &(cr, cg, cb)) in centroids.iter().enumerate() {
            let dist = (sr - cr).powi(2) + (sg - cg).powi(2) + (sb - cb).powi(2);
            if dist < min_dist {
                min_dist = dist;
                best_cluster = c;
            }
        }
        assignments[i] = best_cluster;
        cluster_sizes[best_cluster] += 1;
    }

    // Run K-Means iterations
    for _iter in 0..MAX_KMEANS_ITERATIONS {
        // Update step: recompute centroids
        let mut sums = vec![(0.0_f64, 0.0_f64, 0.0_f64); k];
        cluster_sizes = vec![0usize; k];

        for (i, sample) in samples.iter().enumerate() {
            let cluster = assignments[i];
            sums[cluster].0 += sample.r as f64;
            sums[cluster].1 += sample.g as f64;
            sums[cluster].2 += sample.b as f64;
            cluster_sizes[cluster] += 1;
        }

        for (c, size) in cluster_sizes.iter().enumerate() {
            if *size > 0 {
                centroids[c] = (
                    sums[c].0 / *size as f64,
                    sums[c].1 / *size as f64,
                    sums[c].2 / *size as f64,
                );
            }
        }

        // Assignment step
        let mut changed = false;
        for (i, sample) in samples.iter().enumerate() {
            let (sr, sg, sb) = (sample.r as f64, sample.g as f64, sample.b as f64);
            let mut min_dist = f64::MAX;
            let mut best_cluster = 0;

            for (c, &(cr, cg, cb)) in centroids.iter().enumerate() {
                let dist = (sr - cr).powi(2) + (sg - cg).powi(2) + (sb - cb).powi(2);
                if dist < min_dist {
                    min_dist = dist;
                    best_cluster = c;
                }
            }

            if assignments[i] != best_cluster {
                changed = true;
                assignments[i] = best_cluster;
            }
        }

        if !changed {
            break; // Converged
        }
    }

    // Find the dominant cluster (largest size)
    let dominant_idx = cluster_sizes
        .iter()
        .enumerate()
        .max_by_key(|&(_, &size)| size)
        .map(|(idx, _)| idx)
        .unwrap_or(0);

    let dominant = centroids[dominant_idx];
    let dominant_rgb = RgbSample {
        r: dominant.0.round().clamp(0.0, 255.0) as u8,
        g: dominant.1.round().clamp(0.0, 255.0) as u8,
        b: dominant.2.round().clamp(0.0, 255.0) as u8,
    };

    // Compute variance: average distance from samples to their cluster centers
    let total_variance: f64 = samples
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let c = centroids[assignments[i]];
            let dr = s.r as f64 - c.0;
            let dg = s.g as f64 - c.1;
            let db = s.b as f64 - c.2;
            dr * dr + dg * dg + db * db
        })
        .sum();

    let variance = (total_variance / samples.len() as f64).sqrt() / 441.67; // Normalize by max possible distance (sqrt(3*255^2))

    let active_clusters = cluster_sizes.iter().filter(|&&s| s > 0).count();

    debug!(
        "K-Means: {} samples, {} clusters, dominant=#{:02x}{:02x}{:02x}, variance={:.4}",
        samples.len(),
        active_clusters,
        dominant_rgb.r,
        dominant_rgb.g,
        dominant_rgb.b,
        variance,
    );

    (dominant_rgb, active_clusters, variance)
}

/// Compute the average RGB value from a set of samples.
fn average_rgb(samples: &[RgbSample]) -> RgbSample {
    if samples.is_empty() {
        return RgbSample { r: 0, g: 0, b: 0 };
    }

    let sum = samples.iter().fold((0u64, 0u64, 0u64), |acc, s| {
        (acc.0 + s.r as u64, acc.1 + s.g as u64, acc.2 + s.b as u64)
    });

    let count = samples.len() as u64;
    RgbSample {
        r: (sum.0 / count) as u8,
        g: (sum.1 / count) as u8,
        b: (sum.2 / count) as u8,
    }
}

/// Compute average luminance of a set of samples (0.0 = black, 1.0 = white).
fn compute_avg_luminance(samples: &[RgbSample]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }

    let total_luminance: f64 = samples
        .iter()
        .map(|s| {
            // Standard luminance formula
            0.2126 * (s.r as f64 / 255.0)
                + 0.7152 * (s.g as f64 / 255.0)
                + 0.0722 * (s.b as f64 / 255.0)
        })
        .sum();

    total_luminance / samples.len() as f64
}

/// Detect a linear gradient by sampling along horizontal and vertical paths.
///
/// Returns `Some(CSS_gradient_string)` if a gradient is detected, `None` otherwise.
fn detect_gradient(
    preprocessed: &PreprocessedImage,
    contour: &Contour,
) -> Option<String> {
    let margin_x = (contour.width as f64 * 0.10).round() as i32;
    let margin_y = (contour.height as f64 * 0.10).round() as i32;

    let inner_x = (contour.x + margin_x).max(0) as u32;
    let inner_y = (contour.y + margin_y).max(0) as u32;
    let inner_w = (contour.width - 2 * margin_x).max(1) as u32;
    let inner_h = (contour.height - 2 * margin_y).max(1) as u32;

    // Sample horizontally at center
    let center_y = inner_y + inner_h / 2;
    let mut h_samples: Vec<(u32, u32, u32)> = Vec::new();

    for x in (inner_x..inner_x + inner_w).step_by(3.max(inner_w as usize / 20)) {
        if let Some((r, g, b, _a)) = preprocessed.rgba_at(x, center_y) {
            h_samples.push((r as u32, g as u32, b as u32));
        }
    }

    if h_samples.len() < 3 {
        return None;
    }

    // Check for significant variation along horizontal path
    let h_variance = sample_variance(&h_samples);

    // Sample vertically at center
    let center_x = inner_x + inner_w / 2;
    let mut v_samples: Vec<(u32, u32, u32)> = Vec::new();

    for y in (inner_y..inner_y + inner_h).step_by(3.max(inner_h as usize / 20)) {
        if let Some((r, g, b, _a)) = preprocessed.rgba_at(center_x, y) {
            v_samples.push((r as u32, g as u32, b as u32));
        }
    }

    if v_samples.len() < 3 {
        return None;
    }

    let v_variance = sample_variance(&v_samples);

    // Determine gradient direction based on which axis has more variation
    if v_variance > h_variance && v_variance > 500.0 {
        // Vertical gradient (most common)
        let start = &v_samples.first()?;
        let mid = &v_samples.get(v_samples.len() / 2)?;
        let end = &v_samples.last()?;

        Some(format!(
            "linear-gradient(180deg, #{:02x}{:02x}{:02x}, #{:02x}{:02x}{:02x}, #{:02x}{:02x}{:02x})",
            start.0 as u8, start.1 as u8, start.2 as u8,
            mid.0 as u8, mid.1 as u8, mid.2 as u8,
            end.0 as u8, end.1 as u8, end.2 as u8,
        ))
    } else if h_variance > 500.0 {
        // Horizontal gradient
        let start = &h_samples.first()?;
        let mid = &h_samples.get(h_samples.len() / 2)?;
        let end = &h_samples.last()?;

        Some(format!(
            "linear-gradient(90deg, #{:02x}{:02x}{:02x}, #{:02x}{:02x}{:02x}, #{:02x}{:02x}{:02x})",
            start.0 as u8, start.1 as u8, start.2 as u8,
            mid.0 as u8, mid.1 as u8, mid.2 as u8,
            end.0 as u8, end.1 as u8, end.2 as u8,
        ))
    } else {
        None
    }
}

/// Compute the variance of a set of RGB samples.
fn sample_variance(samples: &[(u32, u32, u32)]) -> f64 {
    if samples.len() < 2 {
        return 0.0;
    }

    let n = samples.len() as f64;
    let mean_r = samples.iter().map(|s| s.0).sum::<u32>() as f64 / n;
    let mean_g = samples.iter().map(|s| s.1).sum::<u32>() as f64 / n;
    let mean_b = samples.iter().map(|s| s.2).sum::<u32>() as f64 / n;

    let variance: f64 = samples
        .iter()
        .map(|s| {
            let dr = s.0 as f64 - mean_r;
            let dg = s.1 as f64 - mean_g;
            let db = s.2 as f64 - mean_b;
            dr * dr + dg * dg + db * db
        })
        .sum();

    variance / n
}

/// Convert RGB components to a hex color string (e.g., "#1e293b").
pub fn rgb_to_hex(r: u8, g: u8, b: u8) -> String {
    format!("#{:02x}{:02x}{:02x}", r, g, b)
}

/// Darken a hex color by a given percentage (0.0 to 1.0).
/// Used for generating hover/focus states.
pub fn darken_hex(hex: &str, amount: f64) -> String {
    let hex = hex.trim_start_matches('#');

    let r = u8::from_str_radix(&hex[0..2], 16).unwrap_or(0);
    let g = u8::from_str_radix(&hex[2..4], 16).unwrap_or(0);
    let b = u8::from_str_radix(&hex[4..6], 16).unwrap_or(0);

    let darken_factor = 1.0 - amount.clamp(0.0, 1.0);

    let nr = (r as f64 * darken_factor).round().clamp(0.0, 255.0) as u8;
    let ng = (g as f64 * darken_factor).round().clamp(0.0, 255.0) as u8;
    let nb = (b as f64 * darken_factor).round().clamp(0.0, 255.0) as u8;

    rgb_to_hex(nr, ng, nb)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rgb_to_hex() {
        assert_eq!(rgb_to_hex(255, 255, 255), "#ffffff");
        assert_eq!(rgb_to_hex(0, 0, 0), "#000000");
        assert_eq!(rgb_to_hex(59, 130, 246), "#3b82f6");
        assert_eq!(rgb_to_hex(30, 41, 59), "#1e293b");
    }

    #[test]
    fn test_darken_hex() {
        let darkened = darken_hex("#3b82f6", 0.2);
        // 59*0.8 = 47.2 -> 47 -> #2f, 130*0.8=104 -> #68, 246*0.8=196.8->197 -> #c5
        assert_eq!(darkened, "#2f68c5");
    }

    #[test]
    fn test_darken_hex_full() {
        let darkened = darken_hex("#ffffff", 1.0);
        assert_eq!(darkened, "#000000");
    }

    #[test]
    fn test_darken_hex_none() {
        let darkened = darken_hex("#3b82f6", 0.0);
        assert_eq!(darkened, "#3b82f6");
    }

    #[test]
    fn test_darken_hex_clamp() {
        let darkened = darken_hex("#3b82f6", 1.5);
        assert_eq!(darkened, "#000000");
    }

    #[test]
    fn test_kmeans_single_color() {
        let samples = vec![
            RgbSample { r: 100, g: 100, b: 100 };
            50
        ];
        let (dominant, clusters, variance) = kmeans_color_clustering(&samples, 3);
        assert_eq!(dominant.r, 100);
        assert_eq!(dominant.g, 100);
        assert_eq!(dominant.b, 100);
        assert!(clusters >= 1);
        assert!(variance < 0.001);
    }

    #[test]
    fn test_kmeans_two_colors() {
        let mut samples = vec![
            RgbSample { r: 255, g: 0, b: 0 }; // Red
            30
        ];
        samples.extend(vec![
            RgbSample { r: 0, g: 0, b: 255 }; // Blue
            10
        ]);

        let (dominant, _clusters, _variance) = kmeans_color_clustering(&samples, 2);
        // Red should be dominant (more samples)
        assert_eq!(dominant.r, 255);
        assert_eq!(dominant.g, 0);
        assert_eq!(dominant.b, 0);
    }

    #[test]
    fn test_kmeans_empty() {
        let (dominant, clusters, variance) = kmeans_color_clustering(&[], 3);
        assert_eq!(dominant.r, 0);
        assert_eq!(clusters, 1);
        assert!(variance.abs() < f64::EPSILON);
    }

    #[test]
    fn test_compute_avg_luminance() {
        let samples = vec![
            RgbSample { r: 0, g: 0, b: 0 },   // Black: 0.0
            RgbSample { r: 255, g: 255, b: 255 }, // White: 1.0
        ];
        let lum = compute_avg_luminance(&samples);
        assert!((lum - 0.5).abs() < 0.05);
    }

    #[test]
    fn test_compute_avg_luminance_empty() {
        let lum = compute_avg_luminance(&[]);
        assert!(lum.abs() < f64::EPSILON);
    }

    #[test]
    fn test_sample_variance() {
        // All same -> zero variance
        let samples = vec![(100u32, 100u32, 100u32); 10];
        let var = sample_variance(&samples);
        assert!(var < 0.1);
    }

    #[test]
    fn test_sample_variance_high() {
        let samples = vec![
            (0u32, 0u32, 0u32),
            (255u32, 255u32, 255u32),
        ];
        let var = sample_variance(&samples);
        assert!(var > 10000.0);
    }

    #[test]
    fn test_sample_inner_60_percent_small_contour() {
        let dir = std::env::temp_dir().join(format!("kage_sample_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let path = dir.join("test.png");
        let img = image::RgbaImage::new(50, 50);
        img.save(&path).unwrap();

        let preprocessed = PreprocessedImage::from_path(&path).unwrap();
        let contour = Contour {
            id: 0,
            x: 0,
            y: 0,
            width: 50,
            height: 50,
            area: 2500.0,
            parent: -1,
            first_child: -1,
            next_sibling: -1,
            prev_sibling: -1,
            depth: 0,
        };

        let samples = sample_inner_60_percent(&preprocessed, &contour);
        assert!(!samples.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
