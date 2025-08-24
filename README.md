# Price Action 课程语义搜索

对 31 期价格行为学专题课的语音转录文本进行向量化，支持中文语义搜索。

## 架构

- **转录**：Python + OpenAI Whisper，音频 → 文本
- **向量化 & 搜索**：Rust + `bge-small-zh-v1.5` 本地 ONNX 模型（512 维），纯文件存储（`vectors.bin`）

## 快速开始

```bash
# 编译 + 向量化 + 部署到 skill 目录
make deploy

# 搜索
make query Q="什么是假突破"
make query Q="支撑阻力" TOP=5
```

## 命令

| 命令 | 说明 |
|------|------|
| `make build` | 编译 release 二进制 |
| `make vectorize` | 向量化 transcripts/ 生成 vectors.bin |
| `make query Q=问题` | 语义搜索（可选 TOP=N） |
| `make deploy` | 编译 + 向量化 + 拷贝到 skill 目录 |
| `make transcribe` | 转录 audio/ 中的音频文件 |

## 项目结构

```
transcripts/          # 31 期课程转录文本
src/main.rs           # Rust CLI（vectorize / search）
.claude/skills/pa/
  assets/
    model_quantized.onnx   # bge-small-zh-v1.5 量化模型
    tokenizer.txt          # tokenizer
    vectors.bin            # 向量库（388 chunks, ~1.6MB）
  scripts/
    price_action           # 编译后的二进制
```
