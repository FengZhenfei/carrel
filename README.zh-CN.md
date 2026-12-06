# Carrel

[English](README.md) | 中文

[![tests](https://github.com/FengZhenfei/carrel/actions/workflows/tests.yml/badge.svg)](https://github.com/FengZhenfei/carrel/actions/workflows/tests.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**面向 AI 智能体的本体增强生成（Ontology-Augmented Generation）。**

Carrel 是一个面向 AI 智能体的自托管知识库，自动完成文档解析、索引和检索，并支持可选的知识图谱。智能体通过 API 获取原文、图像和关联事实，再据此组织回答。

你可以用它管理持续更新的产品资料、研究文献、合同、会议纪要等文档。Web 控制台用于管理知识库、模型和处理任务；配套的 [检索 Skill](skills/carrel-search/SKILL.md) 可供 Claude Code、Codex 等智能体接入。

**[0.5.0 检索与代码问答复测](docs/evaluations/retrieval-0.5.0.zh-CN.md)** · [0.4.1 检索测评](docs/evaluations/retrieval-0.4.1.zh-CN.md) · [0.4.0 完整能力测评](docs/evaluations/capability-evaluations-0.4.0.zh-CN.md)

[核心功能](#核心功能) · [能力测评](#知识库能力测评) · [设计思路](#设计思路) · [快速开始](#快速开始) · [接入智能体](#接入智能体) · [文档](#文档)

## 核心功能

Carrel 0.5.0 支持先试建候选图谱，指定版本验证检索效果，再发布已复核的版本。解析和检索也改进了对原文证据的保留和展示。[更新内容与升级步骤](docs/releases/0.5.0.zh-CN.md)

- **多格式解析：** 支持 PDF、Word、PowerPoint、表格、图片、HTML、Markdown、Notebook、源代码及工作流文件，按文件格式采用相应的处理方式。[格式说明](docs/architecture.zh-CN.md#入库流程)。
- **自动更新：** 定时发现文件变化，更新索引，并维护已启用的知识图谱。
- **混合检索：** 结合向量、关键词、图谱和视觉检索，支持自动选择知识库、图文分路重排与排名融合。
- **知识图谱：** 从资料中抽取实体类型、关系和事实，保留来源、时间信息和冲突标记，支持版本比较和限定证据范围的审定更正。
- **智能体接口：** 支持检索、补取上下文、查看原图，以及按需追查图谱关系。
- **Web 控制台：** 配置处理策略，预览切块与图谱，查看任务进度和服务状态，支持中英文切换。

## 知识库能力测评

0.5.0 在 99 道原题的 **77 道**可比原文题中，有 **75 道**在前五条就找到了原文。275 道文字检索题的原文 Hit@5 为 **92.73%**，整份响应的原文证据组覆盖率为 **92.82%**。24 道代码题中，Haiku 只看首轮答全 **13 道**，允许 Skill 补查后答全 **20 道**。[0.5.0 测评与历史对照](docs/evaluations/retrieval-0.5.0.zh-CN.md)

0.4.0 的完整测评另覆盖图谱重建稳定性、时序、冲突与本体治理。[0.4.0 完整技术报告](docs/evaluations/capability-evaluations-0.4.0.zh-CN.md)

## 工作方式

```mermaid
flowchart LR
    D[文档目录] --> P[解析与切块]
    P --> I[向量与关键词索引]
    P --> G[可选的知识图谱]
    I --> R[检索 API]
    G --> R
    R --> A[AI 智能体]
    A -->|补充检索| R
```

Carrel 使用 MinerU 和原生解析器处理文档。Standard 使用 Qdrant、OpenSearch 和 Neo4j；Light 使用内嵌 LanceDB 与 DuckDB，两者均由 SQLite 记录文件和任务状态。模型服务独立部署，可使用本地或兼容的远程接口。完整流程见 [架构说明](docs/architecture.zh-CN.md)。

## 设计思路

Carrel 提供通用的知识存储、检索和证据接口。实体、关系和事实保留来源、时间信息及冲突，供智能体结合原文核对和使用。默认检索保留历史和未来的原文声明；指定时间后筛选相应证据，审定更正记录其适用来源和实体身份。**Agent Loop 插件目前开发中，尚未实现**；其目标是利用这些接口持续学习企业本体，主动向相关人员求证，并维护更正规则。

日常建图通过增量并入处理新增和变化内容，达到配置的时间或变化阈值后整库重建，兼顾更新成本与整体一致性。解析、索引和建图分别维护，重建图谱可以复用已有解析结果和切块，RAG 索引继续保留。

## 运行环境

- Docker 和 Compose v2；Python 应用及后台调度在容器中运行。
- 文本向量接口；处理图片描述时需要视觉语言模型接口；启用建图时需要对话模型接口。
- GPU 解析需要 NVIDIA GPU 和 NVIDIA Container Toolkit。文档解析也支持 CPU，资源需求取决于解析器与资料规模。

| 平台 | 部署方式 |
|---|---|
| Linux + NVIDIA GPU | GPU 解析，需要 NVIDIA Container Toolkit，容器内调度 |
| Linux 无 GPU | CPU 解析，连接其他主机或供应商提供的模型接口 |
| macOS + Docker Desktop | CPU 解析与应用均在容器中运行，包含定时调度 |
| Windows | 使用 WSL2，暂不支持原生 Windows 部署 |

[部署实例](docs/example-setup.zh-CN.md) 介绍了作者在 NVIDIA DGX Spark 上的实际部署，以及更轻量的做法。

## 快速开始

### 1. 部署服务

```bash
git clone https://github.com/FengZhenfei/carrel.git
cd carrel
./deploy.sh --standard --build
# 或选择内嵌存储：
# ./deploy.sh --light --build
```

脚本是可选的快捷入口，负责生成 Compose 配置并启动应用、后台调度及所选依赖，也可以直接使用 Compose。首次启动会下载 MinerU 解析资源。详见[容器部署](deployment/compose/README.zh-CN.md)。

### 2. 配置模型接口

**Standard** 使用 Qdrant、OpenSearch 和 Neo4j；**Light** 使用内嵌 LanceDB 与 DuckDB，
不启动数据库容器。版本在部署目录中固定，两个版本均集成 MinerU。详见[存储版本说明](docs/storage.zh-CN.md)。

在「系统设置」中分别配置 LLM、Embedding 和 Reranker 的接口地址、模型 ID 与 API Key。
注册支持图片输入的 LLM，再为各库选择「多模态模型」，图片、图表理解和表格复核共用该选择。
模型可部署在自己的主机，也可使用云端接口；Carrel 不启动这些模型服务或下载其权重。
详见[模型接口配置](docs/configuration.zh-CN.md#模型接口)。

### 3. 添加资料

打开控制台 **http://127.0.0.1:9800**。将资料放入 `data/runtime/mirror/<目录名>/`，然后在控制台启用该目录。每个启用的目录对应一个知识库，文件由定时任务自动处理。

需要知识图谱时，先在控制台注册对话模型并填写“最大输入”，再为知识库选择模型并启用建图。首次检索前，可在控制台确认服务健康状态和任务进度。

## 接入智能体

为智能体安装配套的 [carrel-search Skill](skills/carrel-search/SKILL.md)，或直接调用检索 API：

容器首次启动会在 `data/config/knowledge-base.env` 中生成 `KB_SEARCH_TOKEN`。
将该值填入 `CARREL_SEARCH_TOKEN`：

```bash
export CARREL_SEARCH_TOKEN='你的检索令牌'
curl -sS http://127.0.0.1:9810/search \
  -H "Authorization: Bearer $CARREL_SEARCH_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"question": "资料中对交付和验收有哪些要求？", "top_k": 8}'
```

智能体部署在其他主机时，在其环境中配置 `CARREL_SEARCH_BASE_URL` 和 `CARREL_SEARCH_TOKEN`。

返回内容包括原文片段，以及可用的图谱证据和图像信息。智能体可以继续补取上下文、查看原图或追查关系，再组织回答。认证、结果状态与引用方式见 [检索与 API](docs/retrieval.zh-CN.md)。

## 文档

| 文档 | 内容 |
|---|---|
| [配置说明](docs/configuration.zh-CN.md) | 模型接口、资料目录、单库设置与访问控制 |
| [架构说明](docs/architecture.zh-CN.md) | 解析、建图、检索流程与代码结构 |
| [检索与 API](docs/retrieval.zh-CN.md) | 智能体接入、接口、证据状态与评测 |
| [检索与代码问答复测（0.5.0）](docs/evaluations/retrieval-0.5.0.zh-CN.md) | 三套历史原题对照、证据评分勘误与失分原因 |
| [通用检索复测与代码库能力专项（0.4.1）](docs/evaluations/retrieval-0.4.1.zh-CN.md) | 文档检索、图片定位、Skill 补查与跨文件代码分析 |
| [知识库能力测评（0.4.0）](docs/evaluations/capability-evaluations-0.4.0.zh-CN.md) | 完整技术报告：检索、回答、时序、冲突、本体、重建稳定性、耗时与 token 用量 |
| [运维与开发](docs/operations.zh-CN.md) | 控制台、命令行、定时任务、排障和测试 |
| [测试适用范围](docs/testing.zh-CN.md) | 通用回归契约、部署专项检查与真实服务评测 |
| [部署实例](docs/example-setup.zh-CN.md) | 作者在 DGX Spark 上的实际部署、负责同步资料的 Mac，以及更轻量的做法 |
| [容器部署](deployment/compose/README.zh-CN.md) | 应用、数据库、MinerU 与持久化目录配置 |
| [容器部署](deployment/compose/README.zh-CN.md) | 镜像、调度、数据持久化与更新 |
| [systemd](deployment/systemd/README.md) | 源码部署服务与定时任务（英文） |

## 数据与访问

控制台默认仅监听本机。局域网访问需同时配置 `KB_WEB_HOST` 和 `KB_WEB_TOKEN`；远程调用受保护的检索接口前，需配置 `KB_SEARCH_TOKEN`。存储和模型服务只监听 loopback，能挡住其他机器，挡不住同一台机器上浏览器打开的网页，因此不要在这台机器上浏览网页。

文档和图片会发送给你配置的模型接口。使用本地接口时，模型处理也在自有基础设施内完成。详见 [访问控制与数据处理](docs/configuration.zh-CN.md#访问控制与数据处理)。

## 许可证

Carrel 采用 [MIT 许可证](LICENSE)。依赖组件和模型权重各自遵循其许可证，见 [第三方声明](NOTICE.md)。检索 PDF 原始分辨率图片需要通过 `./deploy.sh --with-pdf-images` 安装可选依赖；未安装时使用解析缓存中的图片。
