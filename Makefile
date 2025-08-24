# Price Action 项目快捷命令

SKILL_DIR := .claude/skills/pa
SCRIPTS_DIR := $(SKILL_DIR)/scripts
ASSETS_DIR := $(SKILL_DIR)/assets
BINARY := target/release/price_action

.PHONY: help install v transcribe vectorize query build deploy clean

# 默认目标
help:
	@echo "Price Action 可用命令："
	@echo ""
	@echo "  核心流程："
	@echo "    make transcribe      转录 audio/ 目录中的音频文件"
	@echo "    make vectorize       向量化 transcripts/ 生成 vectors.bin"
	@echo "    make query Q=问题    语义搜索 (可选: TOP=N)"
	@echo ""
	@echo "  构建："
	@echo "    make build           编译 release 二进制"
	@echo "    make deploy          编译 + 向量化 + 拷贝到 skill 目录"
	@echo ""
	@echo "  工具："
	@echo "    make install         安装项目依赖"
	@echo "    make v               进入 uv 虚拟环境 shell"
	@echo "    make clean           清理临时文件"
	@echo ""
	@echo "  示例："
	@echo "    make query Q=\"什么是假突破\""
	@echo "    make query Q=\"支撑阻力\" TOP=5"

# 安装依赖
install:
	uv sync

# 进入虚拟环境
v:
	uv shell

# 转录音频
transcribe:
	uv run python transcribe.py

# 编译 release 二进制
build:
	cargo build --release

# 向量化 transcripts
vectorize: build
	$(BINARY) vectorize

# 语义搜索
query: build
	@if [ -z "$(Q)" ]; then \
		echo "错误: 请提供查询问题，例如: make query Q=\"什么是假突破\""; \
		exit 1; \
	fi
	@if [ -z "$(TOP)" ]; then \
		$(BINARY) search "$(Q)"; \
	else \
		$(BINARY) search "$(Q)" --top $(TOP); \
	fi

# 部署：编译 + 向量化 + 拷贝到 skill 目录
deploy: build vectorize
	@mkdir -p $(SCRIPTS_DIR)
	cp $(BINARY) $(SCRIPTS_DIR)/price_action
	@echo ""
	@echo "已部署到 $(SCRIPTS_DIR)/price_action"
	@ls -lh $(SCRIPTS_DIR)/price_action
	@ls -lh $(ASSETS_DIR)/vectors.bin

# 清理临时文件
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type f -name ".DS_Store" -delete 2>/dev/null || true
	@echo "清理完成"

# 完整工作流：转录 → 向量化 → 部署
all: transcribe deploy
	@echo "转录、向量化、部署完成"
