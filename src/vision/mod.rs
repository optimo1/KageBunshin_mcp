// vision/mod.rs — Core module declarations for the computer vision namespace
//
// Exports the full pipeline orchestrator and result types used by mcp_router.

pub mod preprocess;
pub mod kage;
pub mod colors;
pub mod bunshin;

use std::path::Path;
use tracing::info;

use crate::discovery::{discover_context, CrawlConfig};

/// The top-level result of analyzing a UI screenshot.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AnalysisResult {
    pub canvas_meta: CanvasMeta,
    pub layout_tree: LayoutNode,
    pub config_path: Option<String>,
}

/// Metadata about the processed image canvas.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CanvasMeta {
    pub original_dimensions: Dimensions,
    pub processed_dimensions: Dimensions,
    pub detected_framework: String,
}

/// Width/Height dimensions.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Dimensions {
    pub width: u32,
    pub height: u32,
}

/// A single node in the layout tree — represents a UI element.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LayoutNode {
    pub id: String,
    #[serde(rename = "type")]
    pub node_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inferred_local_component: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub box_model: Option<BoxModel>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub styles: Option<StyleSet>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metrics: Option<TypographyMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub children: Option<Vec<LayoutNode>>,
}

/// The box model dimensions of a UI element (all in pixels or snapped tokens).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct BoxModel {
    pub width: String,
    pub height: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub padding: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub margin: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub left: Option<String>,
}

/// Styling attributes for a UI element.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StyleSet {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bg_color: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub border_radius: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub border: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hover_bg_color: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gradient: Option<String>,
}

/// Typography-specific metrics for text nodes.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TypographyMetrics {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub font_size: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub font_weight: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line_height: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color: Option<String>,
}

/// Execute the full analysis pipeline:
///   1. Discover project config (upward crawl)
///   2. Preprocess image (load, downscale, bilateral filter, Otsu threshold)
///   3. Extract contours (RETR_TREE hierarchy)
///   4. Color profile each element (inner-60% K-Means)
///   5. Snap measurements to nearest design tokens
pub fn analyze_ui_full_pipeline(image_path: &Path) -> Result<AnalysisResult, Box<dyn std::error::Error>> {
    info!("Starting full analysis pipeline for: {}", image_path.display());

    // Step 1: Discover project configuration context
    let parent_dir = image_path.parent().unwrap_or_else(|| Path::new("."));
    let design_ctx = discover_context(parent_dir, &CrawlConfig::default());
    info!(
        "Design context: framework={}, {} tokens, root={:?}",
        design_ctx.detected_framework,
        design_ctx.tokens.len(),
        design_ctx.project_root
    );

    // Step 2: Preprocess the image
    let preprocessed = preprocess::PreprocessedImage::from_path(image_path)?;
    info!(
        "Image preprocessed: {}x{} -> {}x{}",
        preprocessed.original_width,
        preprocessed.original_height,
        preprocessed.processed_width,
        preprocessed.processed_height,
    );

    // Step 3: Extract contours
    let contours = kage::extract_contours(&preprocessed)?;
    info!("Extracted {} contour groups", contours.contours.len());

    // Step 4: Color profile
    let color_profiles = colors::profile_elements(&preprocessed, &contours)?;

    // Step 5: Build the layout tree with snapped tokens
    let layout_tree = bunshin::build_layout_tree(&contours, &color_profiles, &design_ctx)?;

    // Construct the complete analysis result
    let result = AnalysisResult {
        canvas_meta: CanvasMeta {
            original_dimensions: Dimensions {
                width: preprocessed.original_width,
                height: preprocessed.original_height,
            },
            processed_dimensions: Dimensions {
                width: preprocessed.processed_width,
                height: preprocessed.processed_height,
            },
            detected_framework: design_ctx.detected_framework.clone(),
        },
        layout_tree,
        config_path: design_ctx.project_root
            .map(|p| p.to_string_lossy().to_string()),
    };

    info!("Analysis pipeline complete");
    Ok(result)
}
