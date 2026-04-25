# PTX ISA Knowledge Base Setup

当前框架把 PTX ISA 文档当作本地 grep/RAG 知识库，而不是把它硬编码进 prompt。

推荐目录：

```bash
cd /root/mlsys_flashinfer_challenge/ako4all_v2_framework/docs/hardware
git clone --depth=1 https://github.com/FdyCN/PTX-ISA ptx-isa-cn
```

检索方式：

```bash
cd /root/mlsys_flashinfer_challenge/ako4all_v2_framework
python3 agent/retrieve_docs.py --query "warp shuffle reduction memory coalesced" --top-k 8
```

使用原则：

- `ptx-isa-cn` 适合作为中文快速检索和术语定位。
- 涉及 SM100/B200 最新语义时，应回查 NVIDIA 官方 PTX ISA 文档。
- 检索结果只作为代码策略依据，不能替代实际 benchmark 和 Nsight Compute。
- branch packet 中应携带命中的文档片段，方便分智能体生成代码时有明确上下文。
