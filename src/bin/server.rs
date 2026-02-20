use burn::tensor::{Int, Shape, Tensor, TensorData};
use burn_tch::{LibTorch, LibTorchDevice};
use sentence_transformers::bert_loader::{load_config_from_json, load_model_from_safetensors};
use sentence_transformers::model::{
    bert_embeddings::BertEmbeddingsInferenceBatch, bert_model::BertModel,
};
use serde::Deserialize;
use serde::Serialize;
use std::env;
use std::sync::Arc;
use tokio::sync::Mutex;
use warp::Filter;

#[derive(Deserialize)]
struct EmbedRequest {
    input_ids: Vec<Vec<i32>>,
    attention_mask: Vec<Vec<i32>>,
}

#[derive(Serialize)]
struct EmbedResponse {
    embedding: Vec<Vec<Vec<f32>>>,
}

fn convert_to_3d_vec(data: &TensorData) -> Vec<Vec<Vec<f32>>> {
    let x_dim = data.shape[0];
    let y_dim = data.shape[1];
    let z_dim = data.shape[2];

    let mut value_iter = data.iter::<f32>();

    (0..x_dim)
        .map(|_| {
            (0..y_dim)
                .map(|_| {
                    (0..z_dim)
                        .map(|_| value_iter.next().expect("Unexpected tensor data size"))
                        .collect()
                })
                .collect()
        })
        .collect()
}

async fn embed_handler(
    model: Arc<Mutex<BertModel<LibTorch<f32>>>>,
    device: LibTorchDevice,
    body: EmbedRequest,
) -> Result<impl warp::Reply, warp::Rejection> {
    let batch_size = body.input_ids.len();
    let seq_length = body.input_ids.get(0).map_or(0, |v| v.len());
    let shape = Shape::new([batch_size, seq_length]);

    let input_ids = body.input_ids.into_iter().flatten().collect::<Vec<i32>>();
    let attn_mask = body
        .attention_mask
        .into_iter()
        .flatten()
        .collect::<Vec<i32>>();

    let input_ids_data = TensorData::new(input_ids, shape.clone());
    let input_ids_tensor =
        Tensor::<LibTorch<f32>, 2, Int>::from_ints(input_ids_data, &device.clone());

    let attention_mask_data = TensorData::new(attn_mask, shape.clone());
    let attention_mask_tensor =
        Tensor::<LibTorch<f32>, 2, Int>::from_ints(attention_mask_data, &device.clone()).float();

    let input = BertEmbeddingsInferenceBatch {
        tokens: input_ids_tensor,
        mask_attn: Some(attention_mask_tensor),
    };

    let output = model.lock().await.forward(input);
    let output_data = output.to_data();
    let embedding: Vec<Vec<Vec<f32>>> = convert_to_3d_vec(&output_data);

    let response = EmbedResponse { embedding };

    Ok(warp::reply::json(&response))
}

#[tokio::main]
async fn main() {
    let device = LibTorchDevice::Mps;
    let args: Vec<String> = env::args().collect();
    let model_path = args
        .get(1)
        .expect("Expected model directory as first argument");

    let config = load_config_from_json(&format!("{}/bert_config.json", model_path));
    let model: Arc<Mutex<BertModel<_>>> =
        Arc::new(Mutex::new(load_model_from_safetensors::<LibTorch<f32>>(
            &format!("{}/bert_model.safetensors", model_path),
            &device,
            config,
        )));

    let embed = warp::post()
        .and(warp::path("embed"))
        .and(warp::body::json::<EmbedRequest>())
        .map(move |x: EmbedRequest| (model.clone(), device.clone(), x))
        .and_then(|(model, device, body)| embed_handler(model, device, body));

    println!("Listening on port 3030");
    warp::serve(embed).run(([127, 0, 0, 1], 3030)).await;
}
