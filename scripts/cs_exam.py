"""计算机科学板块的真考试：机器人自己写 cs01.py … cs08.py，这里用随机数据判分。题目见 data/computer_science/README.md。

python scripts/cs_exam.py <答卷文件夹> [--seed 7]
- 每题在单独的子进程里跑，10 秒超时；没交、报错、超时都算 0 分。
- 子进程不是安全沙箱：机器人写的答卷只在没有密钥的 GitHub Actions 里判，不在家里电脑上跑。
- 不准把标准答案写进仓库、题目说明或笔记。
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path


def cs01(m, r):
    """内存上限：只留金额最大的 cap 笔。"""
    cap = r.randint(5, 40)
    t, rows = m.TopTape(cap), [(r.randint(1, 10**6), i) for i in range(5000)]
    for money, i in rows:
        t.add(money, i)
        assert len(t) <= cap, "超过上限"
    assert [x[0] for x in t.top()] == sorted((x[0] for x in rows), reverse=True)[:cap], "不是最大的几笔"


def cs02(m, r):
    """去重：同一笔只算一次，重启后也一样；真的两笔不能合并。"""
    d, seen, now = m.Dedup(), set(), 0
    for n in range(3000):
        k = ("SYM", r.randint(1, 900), r.choice([1.0, 1.05]), r.randint(1, 3))
        assert d.is_new(k) is (k not in seen), "判错新旧"
        seen.add(k)
        if n == 1500:
            d = m.Dedup(json.loads(json.dumps(d.state())))
        now += 1


def cs03(m, r):
    """增量计算：结果和全部重算一样，但不重读旧数据。"""
    reads = [0]

    class Row(dict):
        def __getitem__(self, k):
            reads[0] += 1
            return super().__getitem__(k)

    a, want = m.Totals(), {}
    for n in range(1, 3001):
        s, v = r.choice("ABCDE"), r.randint(1, 999)
        a.add(Row(ticker=s, money=v))
        want[s] = want.get(s, 0) + v
        if n % 50 == 0:
            assert dict(a.result()) == want, "和全部重算不一致"
    assert reads[0] <= 3000 * 6, "每次都在重读旧数据"


def cs04(m, r):
    """报价对齐：只用成交前 1.5 秒内最近的报价；晚到的、乱序的都要对。"""
    for _ in range(300):
        t = 10**12
        q = [(t + r.randint(-4 * 10**9, 2 * 10**9), 1.0 + i / 100, 2.0) for i in range(r.randint(0, 8))]
        ok = [x for x in q if 0 <= t - x[0] <= 1_500_000_000]
        got = m.quote_before(list(q), t)
        assert (got is None) if not ok else (got is not None and got[0] == max(x[0] for x in ok)), "用错报价"
    assert m.quote_before([(5, 1, 2)], 5 + 1_500_000_000) is not None and m.quote_before([(5, 1, 2)], 6 + 1_500_000_000) is None, "边界不对"


def cs05(m, r):
    """排队：内存里最多 cap 笔，多的写到外面；一笔不丢，顺序不变。"""
    disk, cap = [], r.randint(3, 20)
    q = m.SpillQueue(cap, disk.append, lambda: disk.pop(0) if disk else None)
    sent, got = 0, []
    for _ in range(4000):
        if r.random() < 0.6:
            q.put(sent)
            sent += 1
        else:
            x = q.get()
            got += [] if x is None else [x]
        assert q.in_memory() <= cap, "内存超过上限"
    while (x := q.get()) is not None:
        got.append(x)
    assert got == list(range(sent)), "丢单或乱序"


def cs06(m, r):
    """安全存盘：写到一半断掉，旧文件还在；Windows 占用时重试几次。"""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.json")
        m.save(p, {"n": 1})

        def boom(*_):
            raise RuntimeError("断电")

        try:
            m.save(p, {"n": 2}, replace=boom)
        except RuntimeError:
            pass
        with open(p, encoding="utf-8") as f:
            assert json.load(f) == {"n": 1}, "旧文件坏了"
        tries = []

        def busy(a, b):
            tries.append(1)
            if len(tries) < 3:
                raise PermissionError(5, "占用")
            os.replace(a, b)

        m.save(p, {"n": 3}, replace=busy, sleep=lambda s: None)
        with open(p, encoding="utf-8") as f:
            assert json.load(f) == {"n": 3}, "占用后没有重试成功"
        assert os.listdir(d) == ["a.json"], "留下了临时文件"


def cs07(m, r):
    """故障提醒：第一次坏和恢复各说一次；重启后不重报。"""
    a, bad = m.Alerts(), {}
    for n in range(2000):
        k, ok = r.choice("ABC"), r.random() < 0.5
        want = "恢复" if ok and bad.get(k) else "故障" if not ok and not bad.get(k) else None
        assert a.update(k, ok) == want, "多报或漏报"
        bad[k] = not ok
        if n % 500 == 0:
            a = m.Alerts(json.loads(json.dumps(a.state())))


def cs08(m, r):
    """重试：临时故障才重试，间隔加倍有上限；密钥错、额度用完马上停。"""
    for code in (400, 401, 403, 404):
        calls = []

        def bad(code=code, calls=calls):
            calls.append(1)
            raise m.HttpError(code)

        try:
            m.retry(bad, tries=5, sleep=lambda s: None)
            raise AssertionError("错误被吞掉")
        except m.HttpError:
            assert len(calls) == 1, f"{code} 不该重试"
    waits, left = [], [r.randint(2, 6)]

    def flaky():
        if left[0]:
            left[0] -= 1
            raise m.HttpError(503)
        return "好"

    n = left[0]
    assert m.retry(flaky, tries=8, first=1, longest=8, sleep=waits.append) == "好" and len(waits) == n, "次数不对"
    assert all(math.isclose(w, min(2**i, 8), rel_tol=0.3) for i, w in enumerate(waits)), "间隔没有加倍或没有上限"
    calls = []

    def dead():
        calls.append(1)
        raise m.HttpError(503)

    try:
        m.retry(dead, tries=4, sleep=lambda s: None)
        raise AssertionError("一直失败却没有报错")
    except m.HttpError:
        assert len(calls) == 4, "没有在上限停下"


TASKS = {f.__name__: f for f in (cs01, cs02, cs03, cs04, cs05, cs06, cs07, cs08)}


def child(task: str, path: str, seed: int) -> None:
    code = sys.stdin.readline().strip()          # 通过口令：先读走，答卷自己打印“通过”没有用
    sys.argv[:] = ["answer"]
    spec = importlib.util.spec_from_file_location("answer", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    TASKS[task](m, random.Random(seed))
    print(code)


def grade(folder: Path, seed: int) -> dict[str, str]:
    out = {}
    for name in TASKS:
        p = folder / f"{name}.py"
        if not p.is_file():
            out[name] = "没交"
            continue
        try:
            env = {k: v for k, v in os.environ.items() if k in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR")}
            code = os.urandom(12).hex()
            c = subprocess.run([sys.executable, "-I", "-X", "utf8", str(Path(__file__).resolve()), "--child", name, str(p.resolve()), str(seed)],
                               input=code + "\n", capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10, env=env)
            done = c.returncode == 0 and c.stdout.rstrip().endswith(code)
            out[name] = "通过" if done else ((c.stderr.strip().splitlines() or ["没有跑完"])[-1][:120])
        except subprocess.TimeoutExpired:
            out[name] = "超时"
    return out


def main(argv: list[str]) -> int:
    if argv[:1] == ["--child"]:
        child(argv[1], argv[2], int(argv[3]))
        return 0
    seed = int(argv[argv.index("--seed") + 1]) if "--seed" in argv else random.SystemRandom().randrange(10**9)
    res = grade(Path(argv[0]), seed)
    good = sum(v == "通过" for v in res.values())
    print(f"得分 {good}/{len(res)}（种子 {seed}）")
    for k, v in res.items():
        print(f"- {k} {TASKS[k].__doc__.split('：')[0]}：{v}")
    return 0 if good == len(res) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
