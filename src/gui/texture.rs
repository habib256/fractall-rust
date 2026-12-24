use egui::ColorImage;
use image::RgbImage;

/// Convertit une RgbImage en ColorImage egui pour affichage.
pub fn rgb_image_to_color_image(img: &RgbImage) -> ColorImage {
    let width = img.width() as usize;
    let height = img.height() as usize;
    ColorImage::from_rgb([width, height], img.as_raw())
}

#[test]
fn rgb_texture_preserves_rows_and_sets_opaque_alpha() {
    let img = RgbImage::from_raw(1, 2, vec![1, 2, 3, 250, 128, 0]).unwrap();
    let texture = rgb_image_to_color_image(&img);
    assert_eq!(texture.size, [1, 2]);
    assert_eq!(texture.pixels[0].to_array(), [1, 2, 3, 255]);
    assert_eq!(texture.pixels[1].to_array(), [250, 128, 0, 255]);
}
