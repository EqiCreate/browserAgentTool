
import subprocess
import re
from pathlib import Path

# 获取 instruct 模型的模板
modelfile = subprocess.check_output(
    ["ollama", "show", "--modelfile", "qwen3:4b-instruct"],
    text=True
)

match = re.search(
    r'TEMPLATE """(.*?)"""',
    modelfile,
    flags=re.DOTALL
)

if not match:
    raise RuntimeError("无法提取 TEMPLATE")

# 使用原版 qwen3:4b 权重，替换为 instruct 模板
content = (
    "FROM qwen3:4b\n"
    'TEMPLATE """' + match.group(1) + '"""\n'
)

Path("Modelfile.template-test").write_text(
    content,
    encoding="utf-8"
)

print("已创建 Modelfile.template-test")
