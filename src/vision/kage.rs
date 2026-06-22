// kage.rs — OpenCV RETR_TREE topological contour extraction and hierarchy analysis
//
// This module extracts structural curves and shapes from the preprocessed binary
// image and organizes them into a nested parent-child topology vector array.
//
// The name "kage" (影) means "shadow" in Japanese — the contours are the shadows
// cast by the UI elements.

use std::collections::HashMap;
use tracing::{debug, info, warn};

use super::preprocess::PreprocessedImage;

/// A single contour extracted from the image, with its hierarchy position.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Contour {
    /// Unique identifier for this contour
    pub id: usize,
    /// Bounding rectangle: x, y, width, height
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
    /// Area of the contour in pixels
    pub area: f64,
    /// Index of the parent contour in the hierarchy (-1 = no parent)
    pub parent: i32,
    /// Index of the first child contour (-1 = no children)
    pub first_child: i32,
    /// Index of the next sibling contour (-1 = no siblings)
    pub next_sibling: i32,
    /// Index of the previous sibling contour (-1 = no siblings)
    pub prev_sibling: i32,
    /// Depth in the hierarchy tree (0 = root level)
    pub depth: i32,
}

/// A collection of extracted contours with their hierarchy.
#[derive(Debug, Clone)]
pub struct ContourHierarchy {
    /// All extracted contours, indexed by position
    pub contours: Vec<Contour>,
    /// Number of root-level contours
    pub root_count: usize,
    /// The processed width these contours were extracted from
    pub width: u32,
    /// The processed height these contours were extracted from
    pub height: u32,
}

/// Minimum contour area (in pixels) to keep — filters out noise.
const MIN_CONTOUR_AREA: f64 = 16.0;

/// Extract all contours from the preprocessed image using OpenCV's RETR_TREE mode.
///
/// RETR_TREE retrieves all contours and creates a full family hierarchy list.
/// Each contour entry has 4 integers: [next, previous, first_child, parent].
pub fn extract_contours(preprocessed: &PreprocessedImage) -> Result<ContourHierarchy, Box<dyn std::error::Error>> {
    use opencv::core::{Mat, Point, Vector};
    use opencv::imgproc;
    use opencv::prelude::*;

    let _width = preprocessed.processed_width as i32;
    let height = preprocessed.processed_height as i32;

    // Create a Mat from the processed binary pixels
    let binary_flat = Mat::from_slice(&preprocessed.pixels)?;
    let binary_mat = binary_flat.reshape(1, height)?;

    // Use Vector<Vector<Point>> for contours with hierarchy from RETR_TREE
    let mut contours_vec: Vector<Vector<Point>> = Vector::new();
    let mut hierarchy_vec: Vector<opencv::core::Vec4i> = Vector::new();

    // Run the contour extraction with RETR_TREE (retrieves full hierarchy)
    imgproc::find_contours_with_hierarchy(
        &binary_mat,
        &mut contours_vec,
        &mut hierarchy_vec,
        imgproc::RETR_TREE,
        imgproc::CHAIN_APPROX_SIMPLE,
        Point::new(0, 0),
    )?;

    let contour_count = contours_vec.len();
    info!("RETR_TREE contour extraction: {} contours found", contour_count);

    // Convert OpenCV types to our native Contour structs
    let mut contours: Vec<Contour> = Vec::with_capacity(contour_count);

    // First pass: build all contour entries
    for i in 0..contour_count {
        let contour = contours_vec.get(i)?;
        let hierarchy = hierarchy_vec.get(i)?;

        // Compute bounding rectangle
        let rect = if !contour.is_empty() {
            imgproc::bounding_rect(&contour)?
        } else {
            opencv::core::Rect::new(0, 0, 0, 0)
        };

        // Compute area
        let area = imgproc::contour_area(&contour, false)?;

        // Extract hierarchy: [next, previous, first_child, parent]
        let next_sibling = hierarchy[0];
        let prev_sibling = hierarchy[1];
        let first_child = hierarchy[2];
        let parent = hierarchy[3];

        // Filter out tiny contours (noise)
        if area < MIN_CONTOUR_AREA {
            continue;
        }

        contours.push(Contour {
            id: i,
            x: rect.x,
            y: rect.y,
            width: rect.width,
            height: rect.height,
            area,
            parent,
            first_child,
            next_sibling,
            prev_sibling,
            depth: 0, // Will compute in second pass
        });
    }

    // Second pass: compute depths by walking up the parent chain
    for i in 0..contours.len() {
        let mut depth = 0i32;
        let mut current_parent = contours[i].parent;

        while current_parent >= 0 {
            // Find the parent contour
            if let Some(parent_idx) = contours.iter().position(|c| c.id as i32 == current_parent) {
                depth += 1;
                current_parent = contours[parent_idx].parent;
            } else {
                break;
            }

            // Safety limit to prevent infinite loops
            if depth > 100 {
                warn!("Contour depth exceeded 100 — possible cycle in hierarchy");
                break;
            }
        }

        contours[i].depth = depth;
    }

    let root_count = contours.iter().filter(|c| c.parent == -1).count();

    debug!(
        "Contours refined: {} total, {} root-level, {} filtered (area < {}px)",
        contours.len(),
        root_count,
        contour_count - contours.len(),
        MIN_CONTOUR_AREA,
    );

    Ok(ContourHierarchy {
        contours,
        root_count,
        width: preprocessed.processed_width,
        height: preprocessed.processed_height,
    })
}

/// Build a mapping of contour ID to its children (for easy tree traversal).
pub fn build_child_map(contours: &[Contour]) -> HashMap<usize, Vec<usize>> {
    let mut children: HashMap<usize, Vec<usize>> = HashMap::new();

    for (idx, contour) in contours.iter().enumerate() {
        if contour.parent >= 0 {
            // Find the parent index in our filtered list
            if let Some(parent_idx) = contours.iter().position(|c| c.id as i32 == contour.parent) {
                children.entry(parent_idx).or_insert_with(Vec::new).push(idx);
            }
        }
    }

    // Sort children by their position (top-left to bottom-right)
    for (_parent, child_vec) in children.iter_mut() {
        child_vec.sort_by(|&a, &b| {
            let ca = &contours[a];
            let cb = &contours[b];
            // Sort by Y first, then X
            ca.y.cmp(&cb.y).then(ca.x.cmp(&cb.x))
        });
    }

    children
}

/// Calculate the relative padding of a child contour within its parent.
/// Returns (padding_top, padding_right, padding_bottom, padding_left) in pixels.
pub fn calculate_relative_padding(child: &Contour, parent: &Contour) -> (f64, f64, f64, f64) {
    let padding_top = (child.y - parent.y) as f64;
    let padding_left = (child.x - parent.x) as f64;
    let padding_bottom = ((parent.y + parent.height) - (child.y + child.height)) as f64;
    let padding_right = ((parent.x + parent.width) - (child.x + child.width)) as f64;

    (padding_top, padding_right, padding_bottom, padding_left)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calculate_relative_padding() {
        let parent = Contour {
            id: 0,
            x: 10,
            y: 10,
            width: 200,
            height: 200,
            area: 40000.0,
            parent: -1,
            first_child: -1,
            next_sibling: -1,
            prev_sibling: -1,
            depth: 0,
        };

        let child = Contour {
            id: 1,
            x: 20,
            y: 30,
            width: 100,
            height: 80,
            area: 8000.0,
            parent: 0,
            first_child: -1,
            next_sibling: -1,
            prev_sibling: -1,
            depth: 1,
        };

        let (top, right, bottom, left) = calculate_relative_padding(&child, &parent);
        assert_eq!(top, 20.0);   // 30 - 10
        assert_eq!(left, 10.0);  // 20 - 10
        assert_eq!(bottom, 100.0); // (10+200) - (30+80) = 210 - 110 = 100
        assert_eq!(right, 90.0);   // (10+200) - (20+100) = 210 - 120 = 90
    }

    #[test]
    fn test_build_child_map_empty() {
        let map = build_child_map(&[]);
        assert!(map.is_empty());
    }

    #[test]
    fn test_build_child_map_single_parent() {
        let contours = vec![
            Contour {
                id: 0,
                x: 0,
                y: 0,
                width: 100,
                height: 100,
                area: 10000.0,
                parent: -1,
                first_child: -1,
                next_sibling: -1,
                prev_sibling: -1,
                depth: 0,
            },
            Contour {
                id: 1,
                x: 10,
                y: 10,
                width: 50,
                height: 50,
                area: 2500.0,
                parent: 0,
                first_child: -1,
                next_sibling: -1,
                prev_sibling: -1,
                depth: 1,
            },
        ];

        let map = build_child_map(&contours);
        assert_eq!(map.len(), 1);
        assert_eq!(map.get(&0).unwrap().len(), 1);
        assert_eq!(map.get(&0).unwrap()[0], 1);
    }

    #[test]
    fn test_build_child_map_sorting() {
        let contours = vec![
            Contour {
                id: 0, x: 0, y: 0, width: 200, height: 200, area: 40000.0,
                parent: -1, first_child: -1, next_sibling: -1, prev_sibling: -1, depth: 0,
            },
            Contour {
                id: 2, x: 10, y: 100, width: 50, height: 50, area: 2500.0,
                parent: 0, first_child: -1, next_sibling: -1, prev_sibling: -1, depth: 1,
            },
            Contour {
                id: 1, x: 10, y: 10, width: 50, height: 50, area: 2500.0,
                parent: 0, first_child: -1, next_sibling: -1, prev_sibling: -1, depth: 1,
            },
        ];

        let map = build_child_map(&contours);
        let children = map.get(&0).unwrap();
        // Should be sorted by Y: idx=2 (y=10, id=1) first, then idx=1 (y=100, id=2)
        assert_eq!(children[0], 2);
        assert_eq!(children[1], 1);
    }

    #[test]
    fn test_extract_contours_from_synthetic_image() {
        let dir = std::env::temp_dir().join(format!("kage_contour_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let path = dir.join("test.png");
        // Create a simple black image with a white rectangle
        let mut img = image::RgbaImage::new(100, 100);
        for y in 10..90 {
            for x in 10..90 {
                img.put_pixel(x, y, image::Rgba([255, 255, 255, 255]));
            }
        }
        img.save(&path).unwrap();

        let preprocessed = PreprocessedImage::from_path(&path).unwrap();
        let hierarchy = extract_contours(&preprocessed).unwrap();

        // We should find at least the outer rectangle contour
        assert!(!hierarchy.contours.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
