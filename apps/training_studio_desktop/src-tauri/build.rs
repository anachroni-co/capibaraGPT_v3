fn main() {
    // Development placeholder; production branding and platform icons follow.
    let path = std::path::Path::new("icons/icon.png");
    if !path.exists() {
        std::fs::create_dir_all("icons").expect("icon directory");
        let file = std::fs::File::create(path).expect("icon file");
        let mut encoder = png::Encoder::new(file, 64, 64);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().expect("PNG header");
        let mut pixels = Vec::new();
        for y in 0i32..64 {
            for x in 0i32..64 {
                let inside = (x-32).pow(2)+(y-32).pow(2)<900;
                pixels.extend_from_slice(if inside { &[13,148,136,255] } else { &[0,0,0,0] });
            }
        }
        writer.write_image_data(&pixels).expect("PNG pixels");
    }
    tauri_build::build()
}
