"""验证 P0-a/P0-b 的 UI 逻辑层：run_deep_eval（三栏输出）与 run_ab（对比表）"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app  # noqa: E402


async def main() -> None:
    q, notes, ref, _hint = app.SAMPLE_CASES[0]
    print("=== run_deep_eval（应返回 4 个值：检索 / 生成 / 规则 / 状态） ===")
    out = await app.run_deep_eval(q, notes, ref, 3, None)
    assert len(out) == 4, f"期望 4 个输出，实际 {len(out)}"
    for label, text in zip(("检索质量", "生成质量", "规则指标", "状态"), out):
        first = str(text).splitlines()[0] if str(text).strip() else "(空)"
        print(f"[{label}] {first[:90]}")

    print("\n=== run_deep_eval 第二次（考察稳定性，重点看忠实度是否还会掉到 0） ===")
    out2 = await app.run_deep_eval(q, notes, ref, 3, None)
    for label, text in zip(("检索质量", "生成质量", "规则指标"), out2[:3]):
        print(f"[{label}] {str(text).splitlines()[0][:90]}")

    print("\n=== run_ab（Tab③ 按钮） ===")
    md, log = await app.run_ab("2 条样本（约 30 秒）")
    print(md[:520])
    print("\n实验文件:", log.replace("\n", " | "))


if __name__ == "__main__":
    asyncio.run(main())
