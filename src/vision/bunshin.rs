// bunshin.rs — Nearest-neighbor snapping, design token alignment, and defensive fallbacks
//
// "Bunshin" (分身) means "doppelganger" or "clone" — this module creates the
// structural doppelganger of the UI by snapping measured values to the nearest
// design tokens from the project configuration.
//
// Key operations:
//   1. Nearest-neighbor search: maps raw pixel measurements to closest design tokens
//   2. Interactive state generation: auto-computes hover/focus state colors
//   3. Component inference: scans src/components/ for matching UI filenames
//   4. Defensive fallbacks: tags unrecognizable elements gracefully

use std::collections::HashMap;
use std::path::Path;
use std::fs;
use tracing::{debug, info};

use super::kage::{self, Contour, ContourHierarchy};
use super::colors::{self, ElementColorProfile};
use super::{BoxModel, LayoutNode, StyleSet, TypographyMetrics};
use crate::discovery::{DesignSystemContext, DesignToken};

/// Build the complete layout tree from extracted contours, color profiles, and design context.
pub fn build_layout_tree(
    hierarchy: &ContourHierarchy,
    color_profiles: &HashMap<usize, ElementColorProfile>,
    design_ctx: &DesignSystemContext,
) -> Result<LayoutNode, Box<dyn std::error::Error>> {
    info!("Building layout tree from {} contours", hierarchy.contours.len());

    // Build child mapping for tree traversal
    let child_map = kage::build_child_map(&hierarchy.contours);

    // Create root canvas node
    let root = LayoutNode {
        id: "root_canvas".to_string(),
        node_type: "container".to_string(),
        content: None,
        inferred_local_component: None,
        box_model: Some(BoxModel {
            width: snap_to_token(hierarchy.width as f64, "width", design_ctx),
            height: snap_to_token(hierarchy.height as f64, "height", design_ctx),
            padding: None,
            margin: None,
            top: None,
            left: None,
        }),
        styles: Some(StyleSet {
            bg_color: None,
            border_radius: None,
            border: None,
            hover_bg_color: None,
            gradient: None,
        }),
        metrics: None,
        children: Some(Vec::new()),
    };

    // Find root-level contours and recursively build children
    let root_indices: Vec<usize> = hierarchy
        .contours
        .iter()
        .enumerate()
        .filter(|(_, c)| c.parent == -1)
        .map(|(i, _)| i)
        .collect();

    let mut children_nodes = Vec::new();
    for &idx in &root_indices {
        if let Some(node) = build_node(
            idx,
            &hierarchy.contours,
            &child_map,
            color_profiles,
            design_ctx,
            None,
        ) {
            children_nodes.push(node);
        }
    }

    let mut root = root;
    root.children = Some(children_nodes);
    Ok(root)
}

/// Recursively build a layout node from a contour index.
fn build_node(
    contour_idx: usize,
    contours: &[Contour],
    child_map: &HashMap<usize, Vec<usize>>,
    color_profiles: &HashMap<usize, ElementColorProfile>,
    design_ctx: &DesignSystemContext,
    parent_contour: Option<&Contour>,
) -> Option<LayoutNode> {
    let contour = &contours[contour_idx];

    // Skip contours that are too small to be meaningful UI elements
    if contour.width < 3 || contour.height < 3 {
        return None;
    }

    // Determine the type of this node based on area ratio and position
    let node_type = classify_node(contour, contours);

    // Get the color profile for this contour (if available)
    let color_profile = color_profiles.get(&contour.id);

    // Build box model with snapped values
    let width_snapped = snap_to_token(contour.width as f64, "spacing", design_ctx);
    let height_snapped = snap_to_token(contour.height as f64, "spacing", design_ctx);

    // Calculate relative padding if we have a parent
    let (padding_top, padding_right, padding_bottom, padding_left) = parent_contour
        .map(|parent| kage::calculate_relative_padding(contour, parent))
        .unwrap_or((0.0, 0.0, 0.0, 0.0));

    let padding_str = if parent_contour.is_some() {
        let pt = snap_to_token(padding_top, "spacing", design_ctx);
        let pr = snap_to_token(padding_right, "spacing", design_ctx);
        let pb = snap_to_token(padding_bottom, "spacing", design_ctx);
        let pl = snap_to_token(padding_left, "spacing", design_ctx);
        format!("{} {} {} {}", pt, pr, pb, pl)
    } else {
        "p-0".to_string()
    };

    let box_model = BoxModel {
        width: width_snapped,
        height: height_snapped,
        padding: Some(padding_str),
        margin: None,
        top: Some(snap_to_token(contour.y as f64, "spacing", design_ctx)),
        left: Some(snap_to_token(contour.x as f64, "spacing", design_ctx)),
    };

    // Build style set
    let styles = build_style_set(contour, color_profile, design_ctx);

    // Recursively build children
    let children_nodes: Vec<LayoutNode> = child_map
        .get(&contour_idx)
        .map(|children| {
            children
                .iter()
                .filter_map(|&child_idx| {
                    build_node(
                        child_idx,
                        contours,
                        child_map,
                        color_profiles,
                        design_ctx,
                        Some(contour),
                    )
                })
                .collect()
        })
        .unwrap_or_default();

    // Generate an ID based on type and position
    let id = generate_element_id(contour, &node_type, contour_idx);

    // Check if this looks like a typography node (small area, text-like proportions)
    let typography_metrics = if is_text_like(contour) {
        Some(TypographyMetrics {
            font_size: Some(snap_to_token(contour.height as f64, "font-size", design_ctx)),
            font_weight: Some("font-normal".to_string()),
            line_height: Some(snap_to_token(contour.height as f64 * 1.4, "spacing", design_ctx)),
            color: color_profile.map(|p| format!("text-[{}]", p.dominant_color)),
        })
    } else {
        None
    };

    Some(LayoutNode {
        id,
        node_type,
        content: None, // Content to be filled by LLM context-driven inference
        inferred_local_component: None,
        box_model: Some(box_model),
        styles: Some(styles),
        metrics: typography_metrics,
        children: if children_nodes.is_empty() {
            None
        } else {
            Some(children_nodes)
        },
    })
}

/// Classify a contour into a UI element type.
fn classify_node(contour: &Contour, _all_contours: &[Contour]) -> String {
    let aspect_ratio = contour.width as f64 / contour.height.max(1) as f64;
    let area = contour.area;

    // Very small elements
    if area < 100.0 {
        return "decoration".to_string();
    }

    // Wide and short -> likely a divider or progress bar
    if aspect_ratio > 8.0 && contour.height < 20 {
        return "divider".to_string();
    }

    // Tall and narrow -> likely an icon or handle
    if aspect_ratio < 0.3 && contour.width < 30 {
        return "icon".to_string();
    }

    // Square-ish and small -> likely an icon or avatar
    if (aspect_ratio - 1.0).abs() < 0.3 && area < 5000.0 {
        return "icon".to_string();
    }

    // Small rectangular -> likely a button or chip
    if aspect_ratio > 1.5 && aspect_ratio < 4.0 && area < 20000.0 {
        return "interactive_element".to_string();
    }

    // Large wide container -> likely a card or section
    if aspect_ratio > 1.2 && area > 10000.0 {
        return "component_wrapper".to_string();
    }

    // Default to container
    "container".to_string()
}

/// Determine if a contour looks like a text element.
fn is_text_like(contour: &Contour) -> bool {
    let aspect_ratio = contour.width as f64 / contour.height.max(1) as f64;
    // Text elements tend to be wider than tall but not extremely wide
    aspect_ratio > 1.2 && aspect_ratio < 15.0 && contour.height < 60 && contour.area < 30000.0
}

/// Build a StyleSet from a color profile and design context.
fn build_style_set(
    contour: &Contour,
    color_profile: Option<&ElementColorProfile>,
    design_ctx: &DesignSystemContext,
) -> StyleSet {
    let mut styles = StyleSet {
        bg_color: None,
        border_radius: None,
        border: None,
        hover_bg_color: None,
        gradient: None,
    };

    // Set background color from profile or infer from contour
    if let Some(profile) = color_profile {
        let hex = &profile.dominant_color;
        // Snap to nearest named color if available
        styles.bg_color = Some(match_color_token(hex, design_ctx));

        // Set gradient if detected
        if let Some(grad) = &profile.gradient {
            styles.gradient = Some(grad.clone());
        }

        // Generate hover state (20% darker)
        let darker = colors::darken_hex(hex, 0.2);
        styles.hover_bg_color = Some(match_color_token(&darker, design_ctx));
    } else {
        // No color profile — infer from the design context's default
        styles.bg_color = Some("bg-slate-900".to_string());
        styles.hover_bg_color = Some("hover:bg-slate-800".to_string());
    }

    // Infer border radius from contour shape
    if contour.width > 0 && contour.height > 0 {
        styles.border_radius = Some(snap_to_token(
            contour.width.min(contour.height) as f64 * 0.1,
            "radius",
            design_ctx,
        ));
    }

    styles
}

/// Generate a human-readable element ID.
fn generate_element_id(_contour: &Contour, node_type: &str, index: usize) -> String {
    let prefix = match node_type {
        "component_wrapper" => "element_card",
        "interactive_element" => "action_btn",
        "container" => "container",
        "divider" => "divider",
        "icon" => "icon",
        "decoration" => "decor",
        _ => "element",
    };
    format!("{}_{:02}", prefix, index)
}

/// Nearest-neighbor snapping: find the closest design token value to a measured pixel value.
///
/// This is the core snapping algorithm. It walks all applicable tokens from the
/// design context and selects the one that minimizes |M - T|.
pub fn snap_to_token(measured: f64, token_category: &str, design_ctx: &DesignSystemContext) -> String {
    if design_ctx.tokens.is_empty() {
        // No tokens available — return raw value
        return format!("w-[{}px]", measured.round() as i32);
    }

    // Collect candidate tokens matching the category
    let candidates: Vec<(&String, &DesignToken)> = design_ctx
        .tokens
        .iter()
        .filter(|(key, _)| key.starts_with(token_category))
        .collect();

    if candidates.is_empty() {
        // Fallback: search all spacing tokens
        let all_spacing: Vec<(&String, &DesignToken)> = design_ctx
            .tokens
            .iter()
            .filter(|(key, _)| key.starts_with("spacing"))
            .collect();

        if !all_spacing.is_empty() {
            return snap_to_nearest(measured, &all_spacing);
        }

        return format!("w-[{}px]", measured.round() as i32);
    }

    snap_to_nearest(measured, &candidates)
}

/// Find the nearest token value and return its CSS class name.
fn snap_to_nearest(measured: f64, candidates: &[(&String, &DesignToken)]) -> String {
    if candidates.is_empty() {
        return format!("[{}px]", measured.round() as i32);
    }

    let mut best_key = &candidates[0].0;
    let mut best_dist = f64::MAX;

    for (key, token) in candidates {
        let token_value = match token {
            DesignToken::Spacing(v) | DesignToken::Radius(v) | DesignToken::FontSize(v) => *v,
            DesignToken::Color(_) => continue, // Skip color tokens in numeric search
            DesignToken::Custom(_, val) => {
                // Try to parse as pixel value
                if let Ok(v) = val.trim_end_matches("px").trim().parse::<f64>() {
                    v
                } else {
                    continue;
                }
            }
        };

        let dist = (measured - token_value).abs();
        if dist < best_dist {
            best_dist = dist;
            best_key = key;
        }
    }

    // Convert token key to Tailwind class
    token_key_to_class(best_key, measured)
}

/// Convert a token key to a CSS/Tailwind class name.
fn token_key_to_class(key: &str, measured: f64) -> String {
    // Handle specific prefixes
    if key.starts_with("spacing-") {
        let value = key.trim_start_matches("spacing-");
        if value == "px" {
            return "px".to_string();
        }
        return format!("p-{}", value);
    }

    if key.starts_with("radius-") {
        let value = key.trim_start_matches("radius-");
        return format!("rounded-{}", value);
    }

    if key.starts_with("font-size-") {
        let value = key.trim_start_matches("font-size-");
        return format!("text-{}", value);
    }

    if key.starts_with("color-") {
        let value = key.trim_start_matches("color-");
        return format!("bg-{}", value.replace('-', "/").replace('_', "-"));
    }

    // Generic: use arbitrary value syntax
    format!("[{}px]", measured.round() as i32)
}

/// Match a hex color to the closest named token in the design context.
fn match_color_token(hex: &str, design_ctx: &DesignSystemContext) -> String {
    let hex_lower = hex.to_lowercase();

    // Direct lookup
    for (key, token) in &design_ctx.tokens {
        if let DesignToken::Color(c) = token {
            if c.to_lowercase() == hex_lower {
                let name = key.trim_start_matches("color-");
                return format!("bg-{}", name.replace('-', "/"));
            }
        }
    }

    // No direct match — return arbitrary value
    format!("bg-[{}]", hex)
}

/// Scan a project directory for component files to map extracted elements.
pub fn scan_component_directory(project_root: &Path) -> Vec<String> {
    let mut components = Vec::new();

    // Common component directories
    let search_paths = vec![
        project_root.join("src/components"),
        project_root.join("src/components/ui"),
        project_root.join("components"),
        project_root.join("app/components"),
    ];

    for dir in &search_paths {
        if !dir.exists() || !dir.is_dir() {
            continue;
        }

        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if let Some(name) = path.file_stem().and_then(|n| n.to_str()) {
                    components.push(name.to_string());
                }
            }
        }
    }

    debug!("Found {} component files in project", components.len());
    components
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::DesignToken;

    fn create_test_design_context() -> DesignSystemContext {
        let mut ctx = DesignSystemContext::default();
        ctx.tokens.insert("spacing-0".to_string(), DesignToken::Spacing(0.0));
        ctx.tokens.insert("spacing-1".to_string(), DesignToken::Spacing(4.0));
        ctx.tokens.insert("spacing-2".to_string(), DesignToken::Spacing(8.0));
        ctx.tokens.insert("spacing-4".to_string(), DesignToken::Spacing(16.0));
        ctx.tokens.insert("spacing-6".to_string(), DesignToken::Spacing(24.0));
        ctx.tokens.insert("spacing-8".to_string(), DesignToken::Spacing(32.0));
        ctx.tokens.insert("spacing-12".to_string(), DesignToken::Spacing(48.0));
        ctx.tokens.insert("radius-sm".to_string(), DesignToken::Radius(2.0));
        ctx.tokens.insert("radius-md".to_string(), DesignToken::Radius(8.0));
        ctx.tokens.insert("radius-lg".to_string(), DesignToken::Radius(16.0));
        ctx.tokens.insert("font-size-sm".to_string(), DesignToken::FontSize(14.0));
        ctx.tokens.insert("font-size-base".to_string(), DesignToken::FontSize(16.0));
        ctx.tokens.insert("font-size-lg".to_string(), DesignToken::FontSize(18.0));
        ctx.tokens.insert("color-primary".to_string(), DesignToken::Color("#3b82f6".to_string()));
        ctx.tokens.insert("color-slate-900".to_string(), DesignToken::Color("#0f172a".to_string()));
        ctx
    }

    #[test]
    fn test_snap_exact_match() {
        let ctx = create_test_design_context();
        let snapped = snap_to_token(16.0, "spacing", &ctx);
        assert_eq!(snapped, "p-4");
    }

    #[test]
    fn test_snap_nearest_match() {
        let ctx = create_test_design_context();
        // 17.0 should snap to 16.0 (spacing-4)
        let snapped = snap_to_token(17.0, "spacing", &ctx);
        assert_eq!(snapped, "p-4");
    }

    #[test]
    fn test_snap_fallback_no_tokens() {
        let ctx = DesignSystemContext::default();
        let snapped = snap_to_token(42.0, "spacing", &ctx);
        assert_eq!(snapped, "w-[42px]");
    }

    #[test]
    fn test_snap_radius() {
        let ctx = create_test_design_context();
        let snapped = snap_to_token(9.0, "radius", &ctx);
        assert_eq!(snapped, "rounded-md");
    }

    #[test]
    fn test_snap_font_size() {
        let ctx = create_test_design_context();
        let snapped = snap_to_token(15.5, "font-size", &ctx);
        // 15.5 is closer to 16 (base, dist=0.5) than 14 (sm, dist=1.5) or 18 (lg, dist=2.5)
        assert_eq!(snapped, "text-base");
    }

    #[test]
    fn test_match_color_token_direct() {
        let ctx = create_test_design_context();
        let matched = match_color_token("#3b82f6", &ctx);
        assert_eq!(matched, "bg-primary");
    }

    #[test]
    fn test_match_color_token_fallback() {
        let ctx = create_test_design_context();
        let matched = match_color_token("#ff0000", &ctx);
        assert_eq!(matched, "bg-[#ff0000]");
    }

    #[test]
    fn test_classify_container() {
        let contour = Contour {
            id: 0,
            x: 0,
            y: 0,
            width: 500,
            height: 300,
            area: 150000.0,
            parent: -1,
            first_child: -1,
            next_sibling: -1,
            prev_sibling: -1,
            depth: 0,
        };
        assert_eq!(classify_node(&contour, &[]), "component_wrapper");
    }

    #[test]
    fn test_classify_button() {
        let contour = Contour {
            id: 0,
            x: 0,
            y: 0,
            width: 120,
            height: 40,
            area: 4800.0,
            parent: -1,
            first_child: -1,
            next_sibling: -1,
            prev_sibling: -1,
            depth: 0,
        };
        assert_eq!(classify_node(&contour, &[]), "interactive_element");
    }

    #[test]
    fn test_classify_divider() {
        let contour = Contour {
            id: 0,
            x: 0,
            y: 0,
            width: 400,
            height: 4,
            area: 1600.0,
            parent: -1,
            first_child: -1,
            next_sibling: -1,
            prev_sibling: -1,
            depth: 0,
        };
        assert_eq!(classify_node(&contour, &[]), "divider");
    }

    #[test]
    fn test_generate_element_id() {
        let contour = Contour {
            id: 0, x: 10, y: 20, width: 100, height: 50,
            area: 5000.0, parent: -1, first_child: -1,
            next_sibling: -1, prev_sibling: -1, depth: 0,
        };
        let id = generate_element_id(&contour, "interactive_element", 0);
        assert_eq!(id, "action_btn_00");
    }

    #[test]
    fn test_is_text_like() {
        let text_like = Contour {
            id: 0, x: 0, y: 0, width: 80, height: 16,
            area: 1280.0, parent: -1, first_child: -1,
            next_sibling: -1, prev_sibling: -1, depth: 0,
        };
        assert!(is_text_like(&text_like));

        let not_text = Contour {
            id: 0, x: 0, y: 0, width: 200, height: 200,
            area: 40000.0, parent: -1, first_child: -1,
            next_sibling: -1, prev_sibling: -1, depth: 0,
        };
        assert!(!is_text_like(&not_text));
    }

    #[test]
    fn test_scan_component_directory_nonexistent() {
        let components = scan_component_directory(Path::new("/nonexistent/path"));
        assert!(components.is_empty());
    }

    #[test]
    fn test_build_style_set_with_profile() {
        let contour = Contour {
            id: 0, x: 0, y: 0, width: 100, height: 50,
            area: 5000.0, parent: -1, first_child: -1,
            next_sibling: -1, prev_sibling: -1, depth: 0,
        };
        let ctx = create_test_design_context();
        let profile = ElementColorProfile {
            contour_id: 0,
            dominant_color: "#3b82f6".to_string(),
            gradient: None,
            variance_pct: 5.0,
            cluster_count: 1,
            luminance: 0.3,
        };

        let styles = build_style_set(&contour, Some(&profile), &ctx);
        assert_eq!(styles.bg_color, Some("bg-primary".to_string()));
        assert!(styles.hover_bg_color.is_some());
        assert!(styles.border_radius.is_some());
    }

    #[test]
    fn test_build_style_set_without_profile() {
        let contour = Contour {
            id: 0, x: 0, y: 0, width: 100, height: 50,
            area: 5000.0, parent: -1, first_child: -1,
            next_sibling: -1, prev_sibling: -1, depth: 0,
        };
        let ctx = DesignSystemContext::default();
        let styles = build_style_set(&contour, None, &ctx);
        assert_eq!(styles.bg_color, Some("bg-slate-900".to_string()));
    }
}
