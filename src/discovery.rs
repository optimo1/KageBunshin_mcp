// discovery.rs — Upward recursive workspace crawler & Tailwind/CSS configuration parser
//
// Starting from the directory containing the target screenshot, this module
// climbs parent directories looking for project configuration anchors:
//   - tailwind.config.js / tailwind.config.ts
//   - package.json
//   - postcss.config.js
//   - theme.ts
//   - *.css files with :root custom property declarations
//
// Parsed tokens are stored in thread-safe memory structures for use by
// the snapping engine (bunshin.rs).

use regex::Regex;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use tracing::{debug, info, warn, trace};

/// A parsed design token extracted from project configuration files.
#[derive(Debug, Clone, PartialEq)]
pub enum DesignToken {
    /// A spacing/sizing value in pixels (e.g., `--spacing-4: 16px`)
    Spacing(f64),
    /// A border radius value in pixels (e.g., `--radius-md: 8px`)
    Radius(f64),
    /// A color identified by its hex value (e.g., `--color-primary: #3b82f6`)
    Color(String),
    /// A font size in pixels (e.g., `--font-size-sm: 14px`)
    FontSize(f64),
    /// A generic key-value token for unclassified properties
    Custom(String, String),
}

/// The complete design system context extracted from a project.
#[derive(Debug, Clone, Default)]
pub struct DesignSystemContext {
    /// Mapping from token name to its parsed value (e.g., "spacing-4" -> Spacing(16.0))
    pub tokens: HashMap<String, DesignToken>,
    /// Frame dimensions inferred from config or defaults
    pub frame_width: u32,
    pub frame_height: u32,
    /// Detected framework name (e.g., "TailwindCSS", "CSS Modules", "Unknown")
    pub detected_framework: String,
    /// Path to the project root where configuration was found
    pub project_root: Option<PathBuf>,
}

/// Search configuration for the upward crawler.
#[derive(Debug, Clone)]
pub struct CrawlConfig {
    /// Maximum parent directories to search upward (default: 10)
    pub max_depth: usize,
    /// Additional file patterns to look for beyond the defaults
    pub extra_anchors: Vec<String>,
}

impl Default for CrawlConfig {
    fn default() -> Self {
        Self {
            max_depth: 10,
            extra_anchors: Vec::new(),
        }
    }
}

/// Discover design system context by crawling upward from `start_path`.
///
/// Returns a `DesignSystemContext` populated from found project configuration,
/// or a default fallback context if no configuration is found.
pub fn discover_context(start_path: &Path, config: &CrawlConfig) -> DesignSystemContext {
    let mut context = DesignSystemContext::default();
    let anchors = build_anchor_patterns(&config.extra_anchors);

    // Walk upward from start_path
    let mut current = if start_path.is_dir() {
        start_path.to_path_buf()
    } else {
        start_path.parent().map(|p| p.to_path_buf()).unwrap_or_else(|| PathBuf::from("."))
    };

    for depth in 0..config.max_depth {
        debug!("Crawling directory [depth={}]: {}", depth, current.display());

        // Check for anchor files in current directory
        if let Ok(entries) = fs::read_dir(&current) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file() {
                    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                        if anchors.iter().any(|a| name == a || name.ends_with(a)) {
                            info!("Found configuration anchor: {}", path.display());
                            parse_config_file(&path, &mut context);
                        }
                    }
                }
            }
        }

        // Look for CSS files with :root custom properties
        if let Ok(entries) = fs::read_dir(&current) {
            for entry in entries.flatten() {
                let path = entry.path();
                if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                    if ext == "css" || ext == "scss" {
                        if let Ok(content) = fs::read_to_string(&path) {
                            if content.contains(":root") || content.contains("--") {
                                parse_css_variables(&content, &mut context);
                                debug!("Parsed CSS variables from: {}", path.display());
                            }
                        }
                    }
                }
            }
        }

        // Check for Tailwind config specifically
        let tailwind_files = ["tailwind.config.js", "tailwind.config.ts"];
        for tf in &tailwind_files {
            let tf_path = current.join(tf);
            if tf_path.exists() {
                parse_tailwind_config(&tf_path, &mut context);
                context.detected_framework = "TailwindCSS".to_string();
                context.project_root = Some(current.clone());
                info!("TailwindCSS detected at: {}", tf_path.display());
            }
        }

        // If we found a project root, stop climbing
        if context.project_root.is_some() {
            break;
        }

        // Climb up
        if let Some(parent) = current.parent() {
            if parent == current {
                break; // Reached filesystem root
            }
            current = parent.to_path_buf();
        } else {
            break;
        }
    }

    // If nothing found, populate with fallback defaults
    if context.tokens.is_empty() {
        info!("No project configuration found — applying standard CSS fallback blueprint");
        context.detected_framework = "CSS Fallback".to_string();
        populate_fallback_tokens(&mut context);
    }

    context
}

/// Build the list of anchor file patterns to search for.
fn build_anchor_patterns(extra: &[String]) -> Vec<String> {
    let mut anchors = vec![
        "tailwind.config.js".to_string(),
        "tailwind.config.ts".to_string(),
        "package.json".to_string(),
        "postcss.config.js".to_string(),
        "theme.ts".to_string(),
    ];
    anchors.extend(extra.iter().cloned());
    anchors
}

/// Parse a configuration file based on its name and type.
fn parse_config_file(path: &Path, context: &mut DesignSystemContext) {
    let name = path.file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_string();

    match name.as_str() {
        n if n == "tailwind.config.js" || n == "tailwind.config.ts" => {
            parse_tailwind_config(path, context);
        }
        n if n == "theme.ts" => {
            parse_theme_ts(path, context);
        }
        n if n == "package.json" => {
            parse_package_json(path, context);
        }
        _ => {
            // Try parsing as a CSS file
            if let Ok(content) = fs::read_to_string(path) {
                parse_css_variables(&content, context);
            }
        }
    }
}

/// Parse Tailwind CSS configuration for theme tokens.
///
/// Uses regex to extract common Tailwind configuration patterns:
/// - theme.extend.spacing
/// - theme.extend.borderRadius
/// - theme.extend.colors
/// - theme.extend.fontSize
fn parse_tailwind_config(path: &Path, context: &mut DesignSystemContext) {
    let content = match fs::read_to_string(path) {
        Ok(c) => c,
        Err(e) => {
            warn!("Failed to read Tailwind config at {}: {}", path.display(), e);
            return;
        }
    };

    context.detected_framework = "TailwindCSS".to_string();

    // Extract spacing values: e.g., `'4': '16px'` or `4: 16`
    let spacing_re = Regex::new(r#"['"]?(\d+(?:\.\d+)?)['"]?\s*:\s*['"]([\d.]+)px['"]"#).unwrap();
    for cap in spacing_re.captures_iter(&content) {
        let key = format!("spacing-{}", &cap[1]);
        let value: f64 = cap[2].parse().unwrap_or(0.0);
        context.tokens.insert(key, DesignToken::Spacing(value));
    }

    // Extract border radius: e.g., `'md': '8px'`
    let radius_re = Regex::new(r#"['"]?(\w+)['"]?\s*:\s*['"]([\d.]+)px['"]"#).unwrap();
    for cap in radius_re.captures_iter(&content) {
        let key = format!("radius-{}", &cap[1]);
        let value: f64 = cap[2].parse().unwrap_or(0.0);
        context.tokens.insert(key, DesignToken::Radius(value));
    }

    // Extract colors: e.g., `'primary': '#3b82f6'`
    let color_re = Regex::new(r#"['"]?(\w+)['"]?\s*:\s*['"](#[0-9a-fA-F]{3,8})['"]"#).unwrap();
    for cap in color_re.captures_iter(&content) {
        let key = format!("color-{}", &cap[1]);
        context.tokens.insert(key, DesignToken::Color(cap[2].to_string()));
    }

    info!(
        "Parsed {} tokens from Tailwind config at {}",
        context.tokens.len(),
        path.display()
    );
}

/// Parse a theme.ts file for custom design tokens.
fn parse_theme_ts(path: &Path, context: &mut DesignSystemContext) {
    let content = match fs::read_to_string(path) {
        Ok(c) => c,
        Err(e) => {
            warn!("Failed to read theme.ts at {}: {}", path.display(), e);
            return;
        }
    };

    // Extract CSS-like custom property assignments
    let var_re = Regex::new(r#""?(--[\w-]+)"?\s*:\s*['"]([^'"]+)['"]"#).unwrap();
    for cap in var_re.captures_iter(&content) {
        let key = cap[1].trim_start_matches("--").to_string();
        let val = cap[2].to_string();

        if val.starts_with('#') {
            context.tokens.insert(format!("color-{}", key), DesignToken::Color(val));
        } else if val.ends_with("px") {
            if let Ok(num) = val.trim_end_matches("px").trim().parse::<f64>() {
                context.tokens.insert(format!("spacing-{}", key), DesignToken::Spacing(num));
            }
        } else {
            context.tokens.insert(key.clone(), DesignToken::Custom(key, val));
        }
    }

    if context.detected_framework == "Unknown" || context.detected_framework.is_empty() {
        context.detected_framework = "Theme System".to_string();
    }

    info!("Parsed {} tokens from theme.ts at {}", context.tokens.len(), path.display());
}

/// Parse package.json for project metadata.
fn parse_package_json(path: &Path, context: &mut DesignSystemContext) {
    let content = match fs::read_to_string(path) {
        Ok(c) => c,
        Err(e) => {
            warn!("Failed to read package.json at {}: {}", path.display(), e);
            return;
        }
    };

    // Detect framework from dependencies
    if content.contains("\"tailwindcss\"") {
        context.detected_framework = "TailwindCSS".to_string();
    } else if content.contains("\"@chakra-ui") {
        context.detected_framework = "Chakra UI".to_string();
    } else if content.contains("\"@mui/material\"") {
        context.detected_framework = "Material UI".to_string();
    } else if content.contains("\"antd\"") {
        context.detected_framework = "Ant Design".to_string();
    } else {
        trace!("No known UI framework detected in package.json");
    }

    debug!("package.json analyzed at: {}", path.display());
}

/// Parse CSS :root custom properties (variables) from a CSS string.
fn parse_css_variables(content: &str, context: &mut DesignSystemContext) {
    // Match `--variable-name: value;` patterns
    let var_re = Regex::new(r"--([\w-]+)\s*:\s*([^;]+)").unwrap();

    for cap in var_re.captures_iter(content) {
        let key = cap[1].to_string();
        let val = cap[2].trim().to_string();

        if val.starts_with('#') {
            let token_key = if key.starts_with("color") {
                key.clone()
            } else {
                format!("color-{}", key)
            };
            context.tokens.insert(token_key, DesignToken::Color(val));
        } else if val.ends_with("px") {
            if let Ok(num) = val.trim_end_matches("px").trim().parse::<f64>() {
                if key.starts_with("spacing") || key.starts_with("space") {
                    context.tokens.insert(key.clone(), DesignToken::Spacing(num));
                } else if key.starts_with("radius") || key.starts_with("rounded") {
                    context.tokens.insert(key.clone(), DesignToken::Radius(num));
                } else if key.starts_with("font-size") || key.starts_with("text") {
                    context.tokens.insert(key.clone(), DesignToken::FontSize(num));
                } else {
                    context.tokens.insert(key.clone(), DesignToken::Custom(key, format!("{}px", num)));
                }
            }
        } else {
            context.tokens.insert(key.clone(), DesignToken::Custom(key, val));
        }
    }
}

/// Populate a context with standard CSS fallback tokens when no project config is found.
fn populate_fallback_tokens(context: &mut DesignSystemContext) {
    let fallbacks: Vec<(&str, f64)> = vec![
        ("spacing-px", 1.0),
        ("spacing-0", 0.0),
        ("spacing-0.5", 2.0),
        ("spacing-1", 4.0),
        ("spacing-2", 8.0),
        ("spacing-3", 12.0),
        ("spacing-4", 16.0),
        ("spacing-5", 20.0),
        ("spacing-6", 24.0),
        ("spacing-8", 32.0),
        ("spacing-10", 40.0),
        ("spacing-12", 48.0),
        ("spacing-16", 64.0),
        ("spacing-20", 80.0),
        ("spacing-24", 96.0),
        ("spacing-32", 128.0),
        ("spacing-40", 160.0),
        ("spacing-48", 192.0),
        ("spacing-56", 224.0),
        ("spacing-64", 256.0),
        ("radius-none", 0.0),
        ("radius-sm", 2.0),
        ("radius-md", 8.0),
        ("radius-lg", 16.0),
        ("radius-xl", 24.0),
        ("radius-full", 9999.0),
        ("font-size-xs", 12.0),
        ("font-size-sm", 14.0),
        ("font-size-base", 16.0),
        ("font-size-lg", 18.0),
        ("font-size-xl", 20.0),
        ("font-size-2xl", 24.0),
        ("font-size-3xl", 30.0),
    ];

    for (key, val) in fallbacks {
        let token = if key.starts_with("spacing") {
            DesignToken::Spacing(val)
        } else if key.starts_with("radius") {
            DesignToken::Radius(val)
        } else if key.starts_with("font-size") {
            DesignToken::FontSize(val)
        } else {
            DesignToken::Custom(key.to_string(), val.to_string())
        };
        context.tokens.insert(key.to_string(), token);
    }

    // Add standard fallback colors
    let color_fallbacks: Vec<(&str, &str)> = vec![
        ("color-white", "#ffffff"),
        ("color-black", "#000000"),
        ("color-slate-50", "#f8fafc"),
        ("color-slate-100", "#f1f5f9"),
        ("color-slate-200", "#e2e8f0"),
        ("color-slate-300", "#cbd5e1"),
        ("color-slate-400", "#94a3b8"),
        ("color-slate-500", "#64748b"),
        ("color-slate-600", "#475569"),
        ("color-slate-700", "#334155"),
        ("color-slate-800", "#1e293b"),
        ("color-slate-900", "#0f172a"),
        ("color-slate-950", "#020617"),
        ("color-blue-500", "#3b82f6"),
        ("color-blue-600", "#2563eb"),
        ("color-blue-700", "#1d4ed8"),
        ("color-red-500", "#ef4444"),
        ("color-green-500", "#22c55e"),
        ("color-yellow-500", "#eab308"),
        ("color-gray-300", "#d1d5db"),
        ("color-gray-400", "#9ca3af"),
        ("color-gray-500", "#6b7280"),
    ];

    for (key, val) in &color_fallbacks {
        context.tokens.insert(key.to_string(), DesignToken::Color(val.to_string()));
    }

    context.frame_width = 1920;
    context.frame_height = 1080;

    debug!("Populated {} fallback tokens", context.tokens.len());
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Helper to create a temporary directory with files.
    /// Uses tempfile for unique, isolated directories per test.
    fn create_temp_project(files: &[(&str, &str)]) -> PathBuf {
        let dir = tempfile::tempdir().expect("Failed to create temp dir");
        let dir_path = dir.path().to_path_buf();

        for (name, content) in files {
            let path = dir_path.join(name);
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() && parent != dir_path {
                    fs::create_dir_all(parent).unwrap();
                }
            }
            // Only create file if content is non-empty, otherwise it's a directory marker
            if !content.is_empty() || !name.ends_with('/') {
                let mut f = fs::File::create(&path).unwrap();
                f.write_all(content.as_bytes()).unwrap();
            } else {
                // It's a directory marker
                fs::create_dir_all(&path).unwrap();
            }
        }

        // Keep the tempdir alive for the duration of the test
        // by leaking it into a static so it's not dropped
        let leaked = Box::leak(Box::new(dir));
        leaked.path().to_path_buf()
    }

    /// Helper to clean up after a test — returns true if the leaked dir was cleaned
    fn cleanup_test(dir: &PathBuf) {
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn test_discover_tailwind_config() {
        let content = r#"
module.exports = {
  theme: {
    extend: {
      spacing: {
        '4': '16px',
        '8': '32px',
        '12': '48px',
      },
      borderRadius: {
        'md': '8px',
        'lg': '16px',
      },
      colors: {
        'primary': '#3b82f6',
        'secondary': '#64748b',
      }
    }
  }
}"#;

        let dir = create_temp_project(&[("tailwind.config.js", content)]);
        let context = discover_context(&dir, &CrawlConfig::default());

        assert_eq!(context.detected_framework, "TailwindCSS");
        assert!(context.tokens.contains_key("spacing-4"));
        assert!(context.tokens.contains_key("spacing-8"));
        assert!(context.tokens.contains_key("radius-md"));
        assert!(context.tokens.contains_key("color-primary"));

        if let Some(DesignToken::Spacing(v)) = context.tokens.get("spacing-4") {
            assert_eq!(*v, 16.0);
        } else {
            panic!("Expected Spacing token for spacing-4");
        }

        if let Some(DesignToken::Color(c)) = context.tokens.get("color-primary") {
            assert_eq!(c, "#3b82f6");
        } else {
            panic!("Expected Color token for color-primary");
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_fallback_when_no_config() {
        let dir = create_temp_project(&[]);
        let context = discover_context(&dir, &CrawlConfig::default());

        assert_eq!(context.detected_framework, "CSS Fallback");
        assert!(context.tokens.contains_key("spacing-4"));
        assert!(context.tokens.contains_key("radius-md"));
        assert!(context.tokens.contains_key("color-slate-900"));

        if let Some(DesignToken::Spacing(v)) = context.tokens.get("spacing-4") {
            assert_eq!(*v, 16.0);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_parse_css_variables() {
        let css = r#"
:root {
    --spacing-1: 4px;
    --spacing-2: 8px;
    --color-primary: #3b82f6;
    --color-secondary: #64748b;
    --radius-md: 8px;
    --font-size-base: 16px;
}"#;

        let mut context = DesignSystemContext::default();
        parse_css_variables(css, &mut context);

        assert!(context.tokens.contains_key("spacing-1"));
        assert!(context.tokens.contains_key("color-primary"));
        assert!(context.tokens.contains_key("radius-md"));
        assert!(context.tokens.contains_key("font-size-base"));

        assert_eq!(context.tokens.len(), 6);
    }

    #[test]
    fn test_discover_from_nested_path() {
        // Create a project with tailwind.config.js in a parent directory
        let dir = create_temp_project(&[
            ("tailwind.config.js", r#"module.exports = { theme: { extend: { spacing: { '2': '8px' } } } }"#),
            ("src/components/button/", ""),
        ]);

        let start_path = dir.join("src/components/button");
        let context = discover_context(&start_path, &CrawlConfig::default());

        assert_eq!(context.detected_framework, "TailwindCSS");
        assert!(context.tokens.contains_key("spacing-2"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_max_depth_respected() {
        let dir = create_temp_project(&[]);
        let deep = dir.join("a").join("b").join("c").join("d").join("e");
        fs::create_dir_all(&deep).unwrap();

        let config = CrawlConfig { max_depth: 3, ..Default::default() };
        let context = discover_context(&deep, &config);

        // Should hit fallback since max_depth is 3 and we're 5 levels deep
        assert_eq!(context.detected_framework, "CSS Fallback");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_empty_extra_anchors() {
        let anchors = build_anchor_patterns(&[]);
        assert!(anchors.contains(&"package.json".to_string()));
        assert!(!anchors.contains(&"custom.config.js".to_string()));
    }

    #[test]
    fn test_extra_anchors_included() {
        let extras = vec!["custom.config.js".to_string(), ".env".to_string()];
        let anchors = build_anchor_patterns(&extras);
        assert!(anchors.contains(&"custom.config.js".to_string()));
        assert!(anchors.contains(&".env".to_string()));
        assert_eq!(anchors.len(), 7); // 5 defaults + 2 extras
    }
}
