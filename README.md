# AI Agent Demo

一个可配置的 AI Agent 框架，支持多种 LLM 提供商和工具调用。

## 特性

- **多 LLM 提供商支持**：OpenAI、Azure OpenAI、以及任何 OpenAI 兼容 API（Ollama、vLLM、LM Studio 等）
- **灵活的配置方式**：YAML 配置文件 / 环境变量 / 代码参数，三重优先级
- **工具/函数调用**：自动注册、类型推断、ReAct 循环执行
- **流式输出**：支持 streaming token 实时输出
- **交互式终端**：Rich 美化的 CLI 交互界面
- **可扩展**：通过装饰器轻松注册自定义工具

## 项目结构

```
ai-agent-demo/
├── ai_agent/
│   ├── __init__.py          # 包入口
│   ├── agent.py             # Agent 核心逻辑（ReAct 循环）
│   ├── config.py            # 配置管理（Pydantic + YAML）
│   ├── llm.py               # LLM 客户端抽象层
│   ├── tools.py             # 工具注册与执行
│   ├── example_tools.py     # 内置示例工具
│   └── main.py              # CLI 入口
├── examples/
│   ├── quick_start.py       # 快速开始示例
│   └── multi_provider.py    # 多提供商配置示例
├── config.yaml              # 默认配置文件
├── .env.example             # 环境变量示例
├── pyproject.toml            # 项目依赖
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
pip install -e .
```

### 2. 配置 API Key

```bash
# 方式一：环境变量
export OPENAI_API_KEY=sk-your-key-here

# 方式二：复制并编辑配置文件
cp config.yaml config.local.yaml
# 编辑 config.local.yaml 中的 api_key 字段
```

### 3. 运行

```bash
# 交互模式（带内置工具）
python -m ai_agent.main

# 指定模型
python -m ai_agent.main --model gpt-4o

# 单次查询
python -m ai_agent.main -q "现在几点？"

# 详细日志模式
python -m ai_agent.main -v

# 纯对话模式（不加载工具）
python -m ai_agent.main --no-tools
```

## 配置方式

### 方式 1：YAML 配置文件

编辑 `config.yaml` 或创建 `config.local.yaml`（优先级更高）：

```yaml
llm:
  provider: "openai"          # openai / azure_openai / custom
  model: "gpt-4o-mini"
  api_key: "sk-..."
  base_url: ""                # 自定义 API 地址
  temperature: 0.7
  max_tokens: 4096

agent:
  system_prompt: "你是一个有用的 AI 助手。"
  max_iterations: 10
  stream: true
  verbose: false
```

### 方式 2：命令行参数

```bash
python -m ai_agent.main \
  --model gpt-4o \
  --temperature 0.5 \
  --system-prompt "你是一个代码专家"
```

### 方式 3：代码中配置

```python
from ai_agent.agent import Agent
from ai_agent.config import AppConfig, LLMConfig, AgentConfig

config = AppConfig(
    llm=LLMConfig(
        provider="openai",
        model="gpt-4o",
        temperature=0.7,
    ),
    agent=AgentConfig(
        system_prompt="你是一个有用的助手。",
        max_iterations=5,
    ),
)

agent = Agent(config=config)
response = agent.chat("你好！")
```

## 多 LLM 提供商

### OpenAI（默认）

```python
agent = Agent(model="gpt-4o")
```

### Azure OpenAI

```yaml
# config.yaml
llm:
  provider: "azure_openai"
  azure:
    api_version: "2024-02-01"
    deployment_name: "my-deployment"
    endpoint: "https://my-resource.openai.azure.com/"
```

### Ollama（本地模型）

```bash
python -m ai_agent.main \
  --provider custom \
  --model llama3.2 \
  --base-url http://localhost:11434/v1 \
  --api-key ollama
```

### vLLM / LM Studio

```python
agent = Agent(
    provider="custom",
    model="meta-llama/Llama-3-8b",
    base_url="http://localhost:8000/v1",
    api_key="unused",
)
```

## 自定义工具

使用装饰器注册工具，参数类型会自动推断为 JSON Schema：

```python
from ai_agent.agent import Agent
from ai_agent.tools import ToolRegistry

tools = ToolRegistry()

@tools.register(description="查询天气信息")
def get_weather(city: str, unit: str = "celsius") -> str:
    """获取指定城市的天气。"""
    # 你的实现逻辑
    return f"{city}: 25°C, 晴"

@tools.register(name="db_query", description="执行数据库查询")
def query_database(sql: str) -> str:
    """执行 SQL 查询并返回结果。"""
    # 你的实现逻辑
    return "query results..."

agent = Agent(tools=tools)
agent.interactive()
```

## 内置工具

| 工具名 | 说明 |
|--------|------|
| `get_current_time` | 获取当前时间 |
| `calculator` | 数学计算 |
| `read_file` | 读取文件内容 |
| `write_file` | 写入文件 |
| `list_directory` | 列出目录内容 |
| `run_command` | 执行 Shell 命令 |
| `search_files` | 在文件中搜索文本 |

## 架构说明

```
用户输入
  │
  ▼
┌──────────┐
│  Agent   │ ← config.yaml / 代码配置 / CLI 参数
│ (ReAct)  │
└──┬───────┘
   │
   ├── 1. 发送消息 + 工具定义 → LLMClient → OpenAI / Azure / Custom API
   │
   ├── 2. LLM 返回 tool_calls?
   │     ├── Yes → 执行工具 → 将结果追加到消息 → 回到步骤 1
   │     └── No  → 返回最终文本响应
   │
   └── 3. 达到 max_iterations 则停止
```
