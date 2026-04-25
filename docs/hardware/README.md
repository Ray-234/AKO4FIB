# Hardware Document Knowledge Base

这个目录用于放本地硬件文档，供 `agent/retrieve_docs.py` 用 `rg` 检索。

推荐初始化：

```bash
cd docs/hardware
git clone --depth=1 https://github.com/FdyCN/PTX-ISA ptx-isa-cn
mkdir -p ptx-isa-official flashinfer cutlass cute blackwell cuda
```

检索示例：

```bash
rg -n -i "shfl|shuffle|warp" docs/hardware
rg -n -i "shared memory|bank conflict|swizzle" docs/hardware
rg -n -i "fp8|nvfp4|block scale" docs/hardware
```

注意：`ptx-isa-cn` 是社区翻译，适合快速查阅和中文理解；涉及 B200/SM100 最新行为时，以 NVIDIA 官方文档为准。
