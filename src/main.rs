/**
 * Price Action 课程语义搜索
 *
 * 用法:
 *   cargo run --release -- vectorize
 *   cargo run --release -- search "什么是假突破" --top 5
 */

use anyhow::{anyhow, Context, Result};
use clap::Parser;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use ndarray::{Array2, Axis};
use ort::session::Session;
use ort::value::TensorRef;
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use std::fs;
use std::io::Write as IoWrite;
use std::num::NonZeroU32;
use std::path::Path;
use std::pin::pin;

// ── 配置 ──

const ASSETS_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/.claude/skills/pa/assets");
const TRANSCRIPTS_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/transcripts");

// 切分参数
const CHUNK_SIZE: usize = 800;
const CHUNK_OVERLAP: usize = 100;

// ── 数据结构 ──

#[derive(Serialize, Deserialize, Clone)]
struct Chunk {
    text: String,
    filename: String,
    episode: i32,
    chunk_index: usize,
    vector: Vec<f32>,
}

// ── 本地嵌入 ──

struct EmbeddingClient {
    session: Session,
    tokenizer: Tokenizer,
}

impl EmbeddingClient {
    fn new() -> Result<Self> {
        let model_path = format!("{}/model_quantized.onnx", ASSETS_DIR);
        let tokenizer_path = format!("{}/tokenizer.txt", ASSETS_DIR);

        let session = Session::builder()?
            .with_intra_threads(4)?
            .commit_from_file(&model_path)?;

        let mut tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow!("加载 tokenizer 失败: {}", e))?;

        // 模型最大序列长度 512，必须截断
        let truncation = tokenizers::TruncationParams {
            max_length: 512,
            ..Default::default()
        };
        tokenizer.with_truncation(Some(truncation))
            .map_err(|e| anyhow!("设置截断失败: {}", e))?;

        Ok(Self { session, tokenizer })
    }

    fn embed(&mut self, text: &str) -> Result<Vec<f32>> {
        let encoding = self.tokenizer.encode(text, true)
            .map_err(|e| anyhow!("Tokenize 失败: {}", e))?;

        let ids = encoding.get_ids();
        let mask = encoding.get_attention_mask();
        let type_ids = encoding.get_type_ids();
        let seq_len = ids.len();

        let input_ids = Array2::from_shape_vec(
            (1, seq_len),
            ids.iter().map(|&x| x as i64).collect(),
        )?;
        let attention_mask = Array2::from_shape_vec(
            (1, seq_len),
            mask.iter().map(|&x| x as i64).collect(),
        )?;
        let token_type_ids = Array2::from_shape_vec(
            (1, seq_len),
            type_ids.iter().map(|&x| x as i64).collect(),
        )?;

        let outputs = self.session.run(ort::inputs![
            "input_ids" => TensorRef::from_array_view(&input_ids)?,
            "attention_mask" => TensorRef::from_array_view(&attention_mask)?,
            "token_type_ids" => TensorRef::from_array_view(&token_type_ids)?,
        ])?;

        let hidden = outputs[0].try_extract_array::<f32>()?;
        let hidden = hidden.into_dimensionality::<ndarray::Ix3>()?;

        // Mean pooling
        let mask_f: Vec<f32> = mask.iter().map(|&x| x as f32).collect();
        let mask_2d = Array2::from_shape_vec((1, seq_len), mask_f)?;
        let mask_3d = mask_2d.insert_axis(Axis(2));

        let masked = &hidden * &mask_3d;
        let summed = masked.sum_axis(Axis(1));
        let count = mask_3d.sum_axis(Axis(1));
        let pooled = &summed / &count;

        // L2 归一化
        let embedding = pooled.row(0);
        let norm = embedding.dot(&embedding).sqrt();
        let normalized: Vec<f32> = embedding.iter().map(|&x| x / norm).collect();

        Ok(normalized)
    }
}

// ── 文本切分 ──

fn split_chunks(text: &str, chunk_size: usize, overlap: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut chunks = Vec::new();
    let mut start = 0;

    while start < chars.len() {
        let end = (start + chunk_size).min(chars.len());
        let chunk: String = chars[start..end].iter().collect();
        chunks.push(chunk);

        if end >= chars.len() {
            break;
        }
        start += chunk_size - overlap;
    }

    chunks
}

/// 从文件名提取集数，如 "专题课 - 001 - ..." -> 1
fn extract_episode(filename: &str) -> i32 {
    let re = regex::Regex::new(r"(\d{3})").unwrap();
    re.find(filename)
        .and_then(|m| m.as_str().parse::<i32>().ok())
        .unwrap_or(0)
}

// ── vectorize 子命令 ──

fn vectorize() -> Result<()> {
    let mut client = EmbeddingClient::new()?;
    let mut all_chunks: Vec<Chunk> = Vec::new();

    let mut entries: Vec<_> = fs::read_dir(TRANSCRIPTS_DIR)?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|ext| ext == "txt"))
        .collect();
    entries.sort_by_key(|e| e.file_name());

    println!("找到 {} 个文件", entries.len());

    for entry in &entries {
        let path = entry.path();
        let filename = path.file_name().unwrap().to_string_lossy().to_string();
        let episode = extract_episode(&filename);
        let content = fs::read_to_string(&path)?;

        let texts = split_chunks(&content, CHUNK_SIZE, CHUNK_OVERLAP);
        println!("  {} -> {} 个 chunk", filename, texts.len());

        for (i, text) in texts.iter().enumerate() {
            let vector = client.embed(text)?;
            all_chunks.push(Chunk {
                text: text.clone(),
                filename: filename.clone(),
                episode,
                chunk_index: i,
                vector,
            });
        }
    }

    // 序列化写入 vectors.bin
    let out_path = format!("{}/vectors.bin", ASSETS_DIR);
    let encoded = bincode::serialize(&all_chunks)?;
    fs::write(&out_path, &encoded)?;

    println!(
        "\n完成！共 {} 个 chunk，已写入 {} ({:.1} MB)",
        all_chunks.len(),
        out_path,
        encoded.len() as f64 / 1_048_576.0
    );

    Ok(())
}

// ── search 子命令 ──

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// 搜索并返回 top-k chunk 及相似度分数（纯数据，不打印）
fn search_chunks(query: &str, top_k: usize) -> Result<Vec<(Chunk, f32)>> {
    let mut client = EmbeddingClient::new()?;

    let bin_path = format!("{}/vectors.bin", ASSETS_DIR);
    if !Path::new(&bin_path).exists() {
        return Err(anyhow!(
            "vectors.bin 不存在，请先运行 vectorize 子命令"
        ));
    }
    let data = fs::read(&bin_path)?;
    let chunks: Vec<Chunk> = bincode::deserialize(&data)?;

    let q_vec = client.embed(query)?;

    let mut scores: Vec<(usize, f32)> = chunks
        .iter()
        .enumerate()
        .map(|(i, c)| (i, cosine_similarity(&q_vec, &c.vector)))
        .collect();
    scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    let results: Vec<(Chunk, f32)> = scores
        .iter()
        .take(top_k)
        .map(|&(idx, score)| (chunks[idx].clone(), score))
        .collect();

    Ok(results)
}

fn search(query: &str, top_k: usize) -> Result<()> {
    println!("查询: {}", query);
    let results = search_chunks(query, top_k)?;
    println!("向量库搜索完成\n");

    for (rank, (chunk, score)) in results.iter().enumerate() {
        let preview: String = chunk.text.chars().take(200).collect();
        println!("[{}] 相似度: {:.4}", rank + 1, score);
        println!("    来源: {} (chunk {})", chunk.filename, chunk.chunk_index);
        println!("    内容: {}\n", preview);
    }

    Ok(())
}

// ── Qwen LLM 推理（llama.cpp Metal 加速）──

const GGUF_MODEL_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/qwen2.5-1.5b-instruct-q4_k_m.gguf"
);

/// 构造 ChatML 格式的 RAG prompt
fn build_rag_prompt(question: &str, chunks: &[(Chunk, f32)]) -> String {
    let mut context = String::new();
    for (i, (chunk, _score)) in chunks.iter().enumerate() {
        context.push_str(&format!(
            "【参考资料 {}】（来源: {}）\n{}\n\n",
            i + 1, chunk.filename, chunk.text
        ));
    }

    format!(
        "<|im_start|>system\n\
         你是价格行为学交易专家助手。根据以下参考资料回答用户问题。\n\
         要求：\n\
         - 只基于参考资料内容回答，不要编造\n\
         - 用简洁清晰的中文回答\n\
         - 如果参考资料不足以回答，请如实说明<|im_end|>\n\
         <|im_start|>user\n\
         {context}\
         问题：{question}<|im_end|>\n\
         <|im_start|>assistant\n"
    )
}

/// ask 子命令：RAG 问答
fn ask(question: &str, top_k: usize, max_tokens: usize, temperature: f32, top_p: f32) -> Result<()> {
    // 1. 检索相关 chunk
    println!("正在搜索相关内容...");
    let results = search_chunks(question, top_k)?;
    println!("找到 {} 个相关片段\n", results.len());

    for (i, (chunk, score)) in results.iter().enumerate() {
        let preview: String = chunk.text.chars().take(80).collect();
        println!("  [{}] {:.4} | {} | {}...", i + 1, score, chunk.filename, preview);
    }
    println!();

    // 2. 构造 prompt
    let prompt = build_rag_prompt(question, &results);

    // 3. 加载模型并生成回答
    println!("正在加载模型 Qwen2.5-1.5B-Instruct (Q4_K_M + Metal)...");

    let backend = LlamaBackend::init()?;

    // Metal: 全部层 offload 到 GPU
    let model_params = pin!(LlamaModelParams::default().with_n_gpu_layers(1000));

    let model = LlamaModel::load_from_file(&backend, GGUF_MODEL_PATH, &model_params)
        .with_context(|| "加载 GGUF 模型失败")?;

    let ctx_params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(8192))
        .with_n_batch(8192);

    let mut ctx = model
        .new_context(&backend, ctx_params)
        .with_context(|| "创建推理上下文失败")?;

    println!("模型加载完成\n--- 回答 ---\n");

    // 4. Tokenize prompt
    let tokens_list = model
        .str_to_token(&prompt, AddBos::Always)
        .with_context(|| "Tokenize 失败")?;

    // 5. Prefill: 提交所有 prompt token
    let mut batch = LlamaBatch::new(tokens_list.len().max(512), 1);
    let last_index = (tokens_list.len() - 1) as i32;
    for (i, token) in (0_i32..).zip(tokens_list.iter()) {
        batch.add(*token, i, &[0], i == last_index)?;
    }
    ctx.decode(&mut batch).with_context(|| "Prefill decode 失败")?;

    // 6. 自回归生成
    let mut sampler = LlamaSampler::chain_simple([
        LlamaSampler::temp(temperature),
        LlamaSampler::top_p(top_p, 1),
        LlamaSampler::penalties(64, 1.1, 0.0, 0.0),
        LlamaSampler::dist(42),
    ]);

    let mut n_cur = batch.n_tokens();
    let n_len = n_cur + max_tokens as i32;
    let mut decoder = encoding_rs::UTF_8.new_decoder();
    let mut output = String::new();

    while n_cur < n_len {
        let token = sampler.sample(&ctx, batch.n_tokens() - 1);
        sampler.accept(token);

        if model.is_eog_token(token) {
            break;
        }

        let piece = model.token_to_piece(token, &mut decoder, true, None)?;
        print!("{}", piece);
        std::io::stdout().flush()?;
        output.push_str(&piece);

        batch.clear();
        batch.add(token, n_cur, &[0], true)?;
        ctx.decode(&mut batch).with_context(|| "Decode 失败")?;
        n_cur += 1;
    }

    println!("\n\n--- 结束 ---");

    Ok(())
}

// ── 主函数 ──

#[derive(clap::Parser)]
#[command(name = "price_action")]
#[command(about = "Price Action 课程语义搜索")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(clap::Subcommand)]
enum Commands {
    /// 向量化所有课程文本
    Vectorize,
    /// 搜索课程内容
    Search {
        /// 查询内容
        query: String,
        /// 返回结果数量
        #[arg(short = 't', long = "top", default_value = "3")]
        top: usize,
    },
    /// RAG 问答：搜索相关内容后用本地 LLM 生成回答
    Ask {
        /// 问题
        question: String,
        /// 检索 chunk 数量
        #[arg(short = 'k', long = "top-k", default_value = "5")]
        top_k: usize,
        /// 最大生成 token 数
        #[arg(short = 'm', long = "max-tokens", default_value = "512")]
        max_tokens: usize,
        /// 采样温度
        #[arg(long, default_value = "0.3")]
        temperature: f32,
        /// Top-p 采样
        #[arg(long, default_value = "0.85")]
        top_p: f32,
    },
}

fn main() -> Result<()> {
    dotenv::dotenv().ok();

    let cli = Cli::parse();

    match cli.command {
        Commands::Vectorize => {
            vectorize()?;
        }
        Commands::Search { query, top } => {
            search(&query, top)?;
        }
        Commands::Ask {
            question,
            top_k,
            max_tokens,
            temperature,
            top_p,
        } => {
            ask(&question, top_k, max_tokens, temperature, top_p)?;
        }
    }

    Ok(())
}
