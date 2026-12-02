//! Inkling 2 image preparation, ported from `dev/tests/server/test_images.py`'s
//! `InklingPrepareTest`: 40px tiles, the 204/153 checkerboard, -1 padding,
//! tile order, the cache's processor key, and the span the placeholder
//! expansion emits.

use std::io::Cursor;

use image::{ExtendedColorType, ImageEncoder, Rgb, RgbImage, Rgba, RgbaImage};
use serde_json::json;

use splash_server::images::images::{prepare_inkling, ImageCache, MAX_PIXELS};
use splash_server::images::prompts::{
    expand_image_pads, prepare_images_with_processor,
};
use splash_server::protocol::ImageProcessor;

/// A solid-color RGB PNG, the Rust analogue of the Python tests' `png_bytes`.
fn png_rgb(width: u32, height: u32, color: [u8; 3]) -> Vec<u8> {
    let image = RgbImage::from_pixel(width, height, Rgb(color));
    let mut buffer = Cursor::new(Vec::new());
    image::codecs::png::PngEncoder::new(&mut buffer)
        .write_image(
            image.as_raw(),
            width,
            height,
            ExtendedColorType::Rgb8,
        )
        .expect("png encodes");
    buffer.into_inner()
}

/// An RGBA PNG whose pixels `pixel` fills in row-major order.
fn png_rgba(width: u32, height: u32, pixel: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
    let mut image = RgbaImage::new(width, height);
    for (x, y, slot) in image.enumerate_pixels_mut() {
        *slot = Rgba(pixel(x, y));
    }
    let mut buffer = Cursor::new(Vec::new());
    image::codecs::png::PngEncoder::new(&mut buffer)
        .write_image(
            image.as_raw(),
            width,
            height,
            ExtendedColorType::Rgba8,
        )
        .expect("png encodes");
    buffer.into_inner()
}

/// The little-endian f32 values the pixels hold.
fn f32_values(pixels: &[u8]) -> Vec<f32> {
    assert_eq!(pixels.len() % 4, 0);
    pixels
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("four-byte f32")))
        .collect()
}

/// One channel as `prepare_inkling` normalizes it: (channel/255 - 0.5)/0.5.
fn normalized(channel: u8) -> f32 {
    ((f64::from(channel) / 255.0 - 0.5) / 0.5) as f32
}

/// Padding's raw -1 before the rescale and normalization.
fn padding_value() -> f32 {
    ((-1.0f64 / 255.0 - 0.5) / 0.5) as f32
}

fn assert_close(actual: f32, expected: f32) {
    assert!(
        (actual - expected).abs() < 1e-6,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn uses_40px_tiles_checkerboard_and_normalized_minus_one_padding() {
    // 1x1 opaque red: one 40px tile, one token, three LE f32 channels.
    let payload = png_rgba(1, 1, |_, _| [255, 0, 0, 255]);
    let prepared = prepare_inkling(&payload, MAX_PIXELS).expect("prepare");
    assert_eq!(
        (prepared.grid_height, prepared.grid_width, prepared.tokens()),
        (1, 1, 1)
    );
    assert_eq!(prepared.processor, ImageProcessor::Inkling);
    assert_eq!(prepared.pixels.len(), 40 * 40 * 3 * 4);
    let values = f32_values(&prepared.pixels);
    assert_eq!(values.len(), 40 * 40 * 3);
    // The source pixel is the opaque red, normalized: (255/255 - .5)/.5 and
    // (0/255 - .5)/.5 per channel.
    assert_eq!(&values[..3], &[1.0, -1.0, -1.0]);
    // The rest of the tile is padding: raw -1, i.e. -1 - 2/255.
    for value in &values[3..6] {
        assert_close(*value, padding_value());
    }
    assert_close(padding_value(), -1.0 - 2.0 / 255.0);
}

#[test]
fn transparency_composites_on_checkerboard() {
    // A 16x1 fully transparent row shows two checkerboard cells: 204 at
    // x = 0..7 and 153 at x = 8..15, before the tile's padding.
    let payload = png_rgba(16, 1, |_, _| [0, 0, 0, 0]);
    let prepared = prepare_inkling(&payload, MAX_PIXELS).expect("prepare");
    assert_eq!((prepared.grid_height, prepared.grid_width), (1, 1));
    let values = f32_values(&prepared.pixels);
    assert_close(values[0], normalized(204));
    assert_close(values[8 * 3], normalized(153));
    assert_close(normalized(204), 204.0 / 255.0 * 2.0 - 1.0);
    assert_close(normalized(153), 153.0 / 255.0 * 2.0 - 1.0);
}

#[test]
fn non_square_image_preserves_image_wide_geometry_and_padding() {
    // 81x41 pads to 120x80: a 3-column, 2-row tile grid.
    let prepared = prepare_inkling(&png_rgb(81, 41, [255, 0, 0]), MAX_PIXELS).expect("prepare");
    assert_eq!((prepared.grid_height, prepared.grid_width), (2, 3));
    assert_eq!(prepared.tokens(), 6);
    assert_eq!(prepared.pixels.len(), 2 * 40 * 3 * 40 * 3 * 4);
    let values = f32_values(&prepared.pixels);
    assert_eq!(values.len(), 3 * 2 * 40 * 40 * 3);
    // [tile row][tile column][40 rows][40 columns][RGB]
    let pixel = |x: usize, y: usize| {
        let offset = (((y / 40) * 3 + x / 40) * 1600 + (y % 40) * 40 + x % 40) * 3;
        &values[offset..offset + 3]
    };
    assert_eq!(pixel(80, 40), [1.0, -1.0, -1.0]);
    for (x, y) in [(81, 40), (0, 41), (119, 79)] {
        for value in pixel(x, y) {
            assert_close(*value, padding_value());
        }
    }
}

#[test]
fn placeholder_and_cache_keep_processor_and_geometry() {
    let payload = png_rgb(41, 1, [200, 30, 30]);
    let cache = ImageCache::new();
    let inkling = cache
        .prepare_with_processor(&payload, MAX_PIXELS, ImageProcessor::Inkling)
        .expect("inkling prepare");
    let qwen = cache
        .prepare_with_processor(&payload, MAX_PIXELS, ImageProcessor::Qwen)
        .expect("qwen prepare");
    // 41x1 pads to 80x40: a 2-column, 1-row tile grid.
    assert_eq!((inkling.grid_height, inkling.grid_width), (1, 2));
    assert_eq!(inkling.tokens(), 2);
    // The processor is part of the cache key, so both preparations live
    // beside each other; the same processor and bytes reuse the entry.
    assert_eq!(cache.stats().entries, 2);
    assert_eq!(
        cache
            .prepare_with_processor(&payload, MAX_PIXELS, ImageProcessor::Inkling)
            .expect("cached inkling prepare"),
        inkling
    );
    assert_ne!(
        (inkling.digest_lo, inkling.digest_hi),
        (qwen.digest_lo, qwen.digest_hi)
    );
    // A Qwen preparation keeps Qwen's patch geometry beside it.
    assert_eq!(qwen.processor, ImageProcessor::Qwen);
    assert_eq!((qwen.grid_height, qwen.grid_width), (4, 104));

    // The placeholder widens to the image's tile count; its span names the
    // Inkling processor and carries the prepared tile pixels.
    let (tokens, spans, pixels) =
        expand_image_pads(&[3, 7, 9], std::slice::from_ref(&inkling), &[1], 7, 1024, true)
            .expect("expand");
    assert_eq!(tokens, [3, 7, 7, 9]);
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].processor, ImageProcessor::Inkling);
    assert_eq!((spans[0].grid_height, spans[0].grid_width), (1, 2));
    assert_eq!(spans[0].pixel_bytes(), inkling.pixels.len());
    assert_eq!(pixels, inkling.pixels);
}

#[test]
fn inkling_images_prepare_for_native_execution() {
    // 41x41 pads to 80x80: a 2x2 tile grid.
    let payload = png_rgb(41, 41, [255, 0, 0]);
    let url = format!(
        "data:image/png;base64,{}",
        base64_encode(&payload)
    );
    let messages = vec![json!({
        "role": "user",
        "content": [{"type": "image_url", "image_url": {"url": url}}],
    })];
    let cache = ImageCache::new();
    let mut no_deadline = || -> Result<(), splash_server::support::errors::ApiError> { Ok(()) };
    let prepared = prepare_images_with_processor(
        &cache,
        &messages,
        MAX_PIXELS,
        ImageProcessor::Inkling,
        u64::MAX,
        false,
        &mut no_deadline,
    )
    .expect("prepare images");
    assert_eq!(prepared.len(), 1);
    assert_eq!(
        (prepared.images()[0].grid_height, prepared.images()[0].grid_width),
        (2, 2)
    );
    assert_eq!(prepared.images()[0].processor, ImageProcessor::Inkling);
}

#[test]
fn text_only_requests_prepare_no_images() {
    let messages = vec![json!({"role": "user", "content": "text only"})];
    let cache = ImageCache::new();
    let mut no_deadline = || -> Result<(), splash_server::support::errors::ApiError> { Ok(()) };
    let prepared = prepare_images_with_processor(
        &cache,
        &messages,
        MAX_PIXELS,
        ImageProcessor::Inkling,
        u64::MAX,
        false,
        &mut no_deadline,
    )
    .expect("prepare images");
    assert_eq!(prepared.len(), 0);
}

#[test]
fn rejects_oversized_padded_image_without_resizing() {
    let payload = png_rgb(41, 41, [200, 30, 30]);
    // 41x41 pads to 80x80 = 6400 pixels; one less than that refuses it
    // instead of resizing, as Inkling's budget is a hard cap.
    let error = prepare_inkling(&payload, 6399).expect_err("padded budget");
    assert_eq!(error.message(), "padded image exceeds the pixel limit");
    // Exactly the padded pixel count fits.
    let prepared = prepare_inkling(&payload, 6400).expect("exact padded budget");
    assert_eq!((prepared.grid_height, prepared.grid_width), (2, 2));
    for budget in [0, MAX_PIXELS + 1] {
        let error = prepare_inkling(&png_rgb(1, 1, [200, 30, 30]), budget)
            .expect_err("invalid image pixel budget");
        assert_eq!(error.message(), "invalid image pixel budget");
    }
}

#[test]
fn digest_matches_python_oracle_for_alpha_gradient() {
    // Python oracle (Pillow 12.3.0): the same 81x41 RGBA gradient through
    // `server.images.prepare_inkling`, whose pixels cover partial alpha,
    // checkerboard parity across tile columns, and the padded rows.
    let prepared = prepare_inkling(
        &png_rgba(81, 41, |x, y| {
            let alpha = (x * 5 + y * 9) % 256;
            let red = (x * 7 + y * 3) % 256;
            let green = (x * 11 + y * 5 + 40) % 256;
            let blue = (x * 13 + y * 17 + 90) % 256;
            [red as u8, green as u8, blue as u8, alpha as u8]
        }),
        MAX_PIXELS,
    )
    .expect("prepare");
    assert_eq!((prepared.grid_height, prepared.grid_width), (2, 3));
    assert_eq!(prepared.pixels.len(), 2 * 40 * 3 * 40 * 3 * 4);
    assert_eq!(prepared.digest_lo, 7010803590209803389);
    assert_eq!(prepared.digest_hi, 11024918074809397897);
}

/// The standard base64 alphabet, which the data URL's payload uses.
fn base64_encode(payload: &[u8]) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.encode(payload)
}
