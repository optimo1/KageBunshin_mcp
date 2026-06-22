// Integration tests for the KageBunshin MCP server
//
// These tests validate end-to-end flows of the full pipeline.
// They use synthetic test images and temporary directories.

use std::io::Write;
use std::path::PathBuf;

/// Helper to create a test PNG image with a simple pattern.
fn create_test_image(path: &PathBuf, width: u32, height: u32) {
    let mut img = image::RgbaImage::new(width, height);

    // Fill with dark background
    for y in 0..height {
        for x in 0..width {
            img.put_pixel(x, y, image::Rgba([15, 23, 42, 255])); // #0f172a
        }
    }

    // Draw a light rectangle (simulating a card)
    for y in height / 4..3 * height / 4 {
        for x in width / 6..5 * width / 6 {
            img.put_pixel(x, y, image::Rgba([30, 41, 59, 255])); // #1e293b
        }
    }

    // Draw a small button inside the card
    for y in height / 2..2 * height / 3 {
        for x in width / 3..2 * width / 3 {
            img.put_pixel(x, y, image::Rgba([59, 130, 246, 255])); // #3b82f6
        }
    }

    img.save(path).unwrap();
}

/// Create a temporary project directory with a tailwind config.
fn create_temp_project() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let project_root = dir.path().to_path_buf();

    // Create tailwind.config.js
    let tw_config = r#"
module.exports = {
  theme: {
    extend: {
      spacing: {
        '4': '16px',
        '6': '24px',
        '8': '32px',
        '12': '48px',
      },
      borderRadius: {
        'md': '8px',
        'lg': '16px',
      },
      colors: {
        'primary': '#3b82f6',
        'dark': '#0f172a',
        'card': '#1e293b',
      }
    }
  }
}"#;

    let mut f = std::fs::File::create(project_root.join("tailwind.config.js")).unwrap();
    f.write_all(tw_config.as_bytes()).unwrap();

    // Create a test CSS file
    let css = r#"
:root {
    --color-bg: #0f172a;
    --color-card: #1e293b;
    --spacing-4: 16px;
}
"#;
    let mut f = std::fs::File::create(project_root.join("styles.css")).unwrap();
    f.write_all(css.as_bytes()).unwrap();

    (dir, project_root)
}

#[test]
fn test_discovery_integration() {
    let (_dir, project_root) = create_temp_project();

    // Create a subdirectory for the "screenshot"
    let screenshot_dir = project_root.join("screenshots");
    std::fs::create_dir_all(&screenshot_dir).unwrap();

    // Run discovery from the screenshot directory
    let ctx = kagebunshin_mcp::discovery::discover_context(
        &screenshot_dir,
        &kagebunshin_mcp::discovery::CrawlConfig::default(),
    );

    assert_eq!(ctx.detected_framework, "TailwindCSS");
    assert!(ctx.tokens.contains_key("spacing-4"));
    assert!(ctx.tokens.contains_key("color-primary"));
    assert!(ctx.project_root.is_some());
}

#[test]
fn test_preprocess_integration() {
    let dir = tempfile::tempdir().unwrap();
    let img_path = dir.path().join("test_ui.png");
    create_test_image(&img_path, 800, 600);

    let preprocessed =
        kagebunshin_mcp::vision::preprocess::PreprocessedImage::from_path(&img_path).unwrap();

    assert_eq!(preprocessed.original_width, 800);
    assert_eq!(preprocessed.original_height, 600);
    assert_eq!(preprocessed.processed_width, 800); // Within 1920x1080
    assert_eq!(preprocessed.processed_height, 600);
    assert!(!preprocessed.pixels.is_empty());
    assert!(!preprocessed.rgba_pixels.is_empty());
}

#[test]
fn test_preprocess_downscale_integration() {
    let dir = tempfile::tempdir().unwrap();
    let img_path = dir.path().join("test_4k.png");
    create_test_image(&img_path, 3840, 2160);

    let preprocessed =
        kagebunshin_mcp::vision::preprocess::PreprocessedImage::from_path(&img_path).unwrap();

    assert_eq!(preprocessed.original_width, 3840);
    assert_eq!(preprocessed.original_height, 2160);
    assert_eq!(preprocessed.processed_width, 1920);
    assert_eq!(preprocessed.processed_height, 1080);
}

#[test]
fn test_edge_map_integration() {
    let dir = tempfile::tempdir().unwrap();
    let img_path = dir.path().join("test.png");
    create_test_image(&img_path, 200, 150);

    let grid =
        kagebunshin_mcp::vision::preprocess::preprocess_to_edge_map(&img_path).unwrap();

    assert_eq!(grid.len(), 150);
    assert_eq!(grid[0].len(), 200);
}

#[test]
fn test_contour_extraction_integration() {
    let dir = tempfile::tempdir().unwrap();
    let img_path = dir.path().join("test.png");
    create_test_image(&img_path, 400, 300);

    let preprocessed =
        kagebunshin_mcp::vision::preprocess::PreprocessedImage::from_path(&img_path).unwrap();
    let hierarchy =
        kagebunshin_mcp::vision::kage::extract_contours(&preprocessed).unwrap();

    // Should find at least the outer canvas contour
    assert!(!hierarchy.contours.is_empty());
    assert!(hierarchy.width > 0);
    assert!(hierarchy.height > 0);
}

#[test]
fn test_color_profiling_integration() {
    let dir = tempfile::tempdir().unwrap();
    let img_path = dir.path().join("test.png");
    create_test_image(&img_path, 200, 150);

    let preprocessed =
        kagebunshin_mcp::vision::preprocess::PreprocessedImage::from_path(&img_path).unwrap();
    let hierarchy =
        kagebunshin_mcp::vision::kage::extract_contours(&preprocessed).unwrap();
    let profiles =
        kagebunshin_mcp::vision::colors::profile_elements(&preprocessed, &hierarchy).unwrap();

    // Color profiles should be found for most contours
    assert!(profiles.len() <= hierarchy.contours.len());
}

#[test]
fn test_layout_tree_integration() {
    let dir = tempfile::tempdir().unwrap();
    let project_root = dir.path().to_path_buf();

    // Create a tailwind config
    let tw_config = r#"module.exports = { theme: { extend: { spacing: { '4': '16px' }, borderRadius: { 'md': '8px' }, colors: { 'primary': '#3b82f6' } } } }"#;
    std::fs::write(project_root.join("tailwind.config.js"), tw_config).unwrap();

    // Create the test image IN the project root (so discovery finds the config)
    let img_path = project_root.join("screenshot.png");
    create_test_image(&img_path, 400, 300);

    let result =
        kagebunshin_mcp::vision::analyze_ui_full_pipeline(&img_path).unwrap();

    assert_eq!(result.canvas_meta.original_dimensions.width, 400);
    assert_eq!(result.canvas_meta.original_dimensions.height, 300);
    assert_eq!(result.canvas_meta.detected_framework, "TailwindCSS");
    assert_eq!(result.layout_tree.id, "root_canvas");
    assert!(result.config_path.is_some());
}

#[test]
fn test_mcp_router_integration() {
    let rt = tokio::runtime::Runtime::new().unwrap();

    // Test the initialize handshake
    let req = r#"{"jsonrpc":"2.0","id":1,"method":"initialize"}"#;
    let response = rt.block_on(
        kagebunshin_mcp::mcp_router::route_request(req),
    ).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&response).unwrap();
    assert_eq!(parsed["jsonrpc"], "2.0");
    assert_eq!(parsed["id"], 1);
    assert!(parsed["result"]["capabilities"].is_object());

    // Test tools/list
    let req = r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#;
    let response = rt.block_on(
        kagebunshin_mcp::mcp_router::route_request(req),
    ).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&response).unwrap();
    assert_eq!(parsed["id"], 2);
    assert!(parsed["result"]["tools"].is_array());
    assert_eq!(parsed["result"]["tools"][0]["name"], "analyze_ui_replica");
}

#[test]
fn test_css_variable_parsing_integration() {
    let dir = tempfile::tempdir().unwrap();

    // Create a CSS file with custom properties
    let css = r#":root { --spacing-4: 16px; --color-primary: #3b82f6; --radius-md: 8px; }"#;
    std::fs::write(dir.path().join("theme.css"), css).unwrap();

    let ctx = kagebunshin_mcp::discovery::discover_context(
        dir.path(),
        &kagebunshin_mcp::discovery::CrawlConfig::default(),
    );

    assert!(ctx.tokens.contains_key("spacing-4"));
    assert!(ctx.tokens.contains_key("color-primary"));
    assert!(ctx.tokens.contains_key("radius-md"));
}

#[test]
fn test_fallback_context_integration() {
    let dir = tempfile::tempdir().unwrap();

    // No config files — should get fallback
    let ctx = kagebunshin_mcp::discovery::discover_context(
        dir.path(),
        &kagebunshin_mcp::discovery::CrawlConfig::default(),
    );

    assert_eq!(ctx.detected_framework, "CSS Fallback");
    assert!(ctx.tokens.contains_key("spacing-4"));
    assert!(ctx.tokens.contains_key("radius-md"));
    assert!(ctx.tokens.contains_key("color-slate-900"));
}

#[test]
fn test_kmeans_color_clustering_integration() {
    let samples: Vec<kagebunshin_mcp::vision::colors::RgbSample> = (0..100)
        .map(|i| kagebunshin_mcp::vision::colors::RgbSample {
            r: (i as u8).wrapping_mul(3),
            g: (i as u8).wrapping_mul(2),
            b: (i as u8).wrapping_mul(5),
        })
        .collect();

    let (dominant, _clusters, _variance) =
        kagebunshin_mcp::vision::colors::kmeans_color_clustering(&samples, 3);

    // Should return some color
    assert!(dominant.r > 0 || dominant.g > 0 || dominant.b > 0);
}
