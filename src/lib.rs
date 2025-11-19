use ort::{
    ep::WebGPU,
    memory::Allocator,
    session::{RunOptions, Session},
    tensor::Shape,
    value::Tensor,
};
use ort_web::{SyncDirection, ValueExt, sync_outputs};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::spawn_local;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console)]
    fn log(s: &str);
}
macro_rules! console_log {
    ($($t:tt)*) => (log(&format_args!($($t)*).to_string()))
}

async fn main_async() -> anyhow::Result<()> {
    ort::set_api(ort_web::api(ort_web::FEATURE_WEBGPU).await?);

    let mut session = Session::builder()?
		.with_execution_providers([WebGPU::default().build().error_on_failure()])?
		.commit_from_url("https://huggingface.co/schmuell/sam-b-fp16/resolve/main/sam_vit_b_01ec64.encoder-fp16.onnx")
		.await?;

    let mut tensor = Tensor::<f32>::new(&Allocator::default(), Shape::new([1, 3, 1024, 1024]))?;

    let run_options = RunOptions::new()?;
    let mut outputs = session
        .run_async(ort::inputs![tensor.view()], &run_options)
        .await?;
    sync_outputs(&mut outputs).await?;

    console_log!(
        "{}",
        outputs["image_embeddings"].try_extract_tensor::<f32>()?.1[0]
    );

    Ok(())
}

#[wasm_bindgen(start)]
pub fn main() {
    std::panic::set_hook(Box::new(console_error_panic_hook::hook));
    spawn_local(async {
        if let Err(e) = main_async().await {
            console_log!("error: {e}");
        }
    });
}
